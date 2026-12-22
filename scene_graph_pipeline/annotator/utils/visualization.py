"""Shared visualization primitives.

All image arrays handled by this module are RGB ``uint8`` arrays.  OpenCV is
used only as a drawing backend; conversion to BGR happens at the file/video
boundary.  Keeping that contract explicit avoids the most common source of
subtly wrong colors in the visualization scripts.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import imageio
import numpy as np

logger = logging.getLogger(__name__)

RGBColor = Tuple[int, int, int]

# High-contrast colors that remain distinguishable on typical robot footage.
DEFAULT_PALETTE_RGB: Tuple[RGBColor, ...] = (
    (0, 220, 0),
    (0, 130, 255),
    (255, 220, 0),
    (255, 0, 200),
    (0, 230, 230),
    (255, 130, 0),
    (170, 0, 255),
    (255, 70, 70),
)


def draw_text(
    image_rgb: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    color_rgb: RGBColor = (255, 255, 255),
    scale: float = 0.5,
    thickness: int = 1,
    outline_rgb: RGBColor = (0, 0, 0),
    outline_width: int = 2,
    clamp_to_image: bool = False,
) -> np.ndarray:
    """Draw outlined text in place and return ``image_rgb`` for composition."""
    x, y = int(origin[0]), int(origin[1])
    if clamp_to_image:
        (text_width, text_height), baseline = cv2.getTextSize(
            str(text), cv2.FONT_HERSHEY_SIMPLEX, scale, thickness,
        )
        margin = outline_width + thickness + 1
        x = int(np.clip(x, margin, max(margin, image_rgb.shape[1] - text_width - margin)))
        y = int(np.clip(
            y, text_height + margin,
            max(text_height + margin, image_rgb.shape[0] - baseline - margin),
        ))
    org = (x, y)
    cv2.putText(
        image_rgb, str(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale,
        outline_rgb, thickness + outline_width, cv2.LINE_AA,
    )
    cv2.putText(
        image_rgb, str(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale,
        color_rgb, thickness, cv2.LINE_AA,
    )
    return image_rgb


def draw_badge(
    image_rgb: np.ndarray,
    center: Tuple[float, float],
    text: str,
    color_rgb: RGBColor,
    radius: int = 11,
) -> np.ndarray:
    """Draw a compact numbered badge used to link an object to a legend row."""
    x, y = int(round(center[0])), int(round(center[1]))
    cv2.circle(image_rgb, (x, y), radius, color_rgb, -1, cv2.LINE_AA)
    cv2.circle(image_rgb, (x, y), radius, (0, 0, 0), 1, cv2.LINE_AA)
    font_scale = 0.45 if len(str(text)) <= 2 else 0.36
    (tw, th), _ = cv2.getTextSize(
        str(text), cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2,
    )
    cv2.putText(
        image_rgb, str(text), (x - tw // 2, y + th // 2),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 2, cv2.LINE_AA,
    )
    return image_rgb


def normalize_mask(mask: np.ndarray, image_shape: Sequence[int]) -> np.ndarray:
    """Return a boolean mask resized to ``image_shape[:2]`` when necessary."""
    target_h, target_w = int(image_shape[0]), int(image_shape[1])
    result = np.asarray(mask).astype(bool)
    if result.shape != (target_h, target_w):
        result = cv2.resize(
            result.astype(np.uint8), (target_w, target_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    return result


def overlay_mask(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    color_rgb: RGBColor,
    alpha: float = 0.4,
    contour_thickness: int = 1,
) -> np.ndarray:
    """Alpha-blend one mask onto an RGB image and optionally draw its contour."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    result = np.asarray(image_rgb).copy()
    mask_bool = normalize_mask(mask, result.shape)
    if not mask_bool.any():
        return result

    source = result[mask_bool].astype(np.float32)
    color = np.asarray(color_rgb, dtype=np.float32)
    result[mask_bool] = np.clip(
        np.rint((1.0 - alpha) * source + alpha * color), 0, 255,
    ).astype(np.uint8)

    if contour_thickness > 0:
        contours, _ = cv2.findContours(
            mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(
            result, contours, -1, color_rgb, contour_thickness, cv2.LINE_AA,
        )
    return result


def mask_centroid(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    """Return the mask centroid as ``(x, y)``, or ``None`` for an empty mask."""
    ys, xs = np.where(np.asarray(mask).astype(bool))
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def draw_wireframe(
    image_rgb: np.ndarray,
    points_2d: np.ndarray,
    edges: Iterable[Tuple[int, int]],
    color_rgb: RGBColor,
    thickness: int = 1,
) -> np.ndarray:
    """Draw finite 2D wireframe edges in place."""
    points = np.asarray(points_2d)
    for start, end in edges:
        p1, p2 = points[start], points[end]
        if not (np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
            continue
        cv2.line(
            image_rgb,
            (int(round(p1[0])), int(round(p1[1]))),
            (int(round(p2[0])), int(round(p2[1]))),
            color_rgb, thickness, cv2.LINE_AA,
        )
    return image_rgb


def make_info_panel(
    height: int,
    title: str,
    header_lines: Sequence[str] = (),
    rows: Sequence[Tuple[RGBColor, str, Sequence[str]]] = (),
    width: int = 300,
    background_rgb: RGBColor = (28, 30, 34),
) -> np.ndarray:
    """Build a consistent side panel for per-frame status and object legends."""
    panel = np.full((int(height), int(width), 3), background_rgb, dtype=np.uint8)
    y = 27
    draw_text(panel, title, (12, y), (255, 255, 255), 0.52, 1)
    y += 24
    for line in header_lines:
        draw_text(panel, line, (12, y), (205, 210, 218), 0.40, 1)
        y += 18

    y += 3
    cv2.line(panel, (10, y), (width - 10, y), (85, 88, 94), 1)
    y += 22
    for color, label, detail_lines in rows:
        if y > height - 18:
            draw_text(panel, "...", (12, height - 10), (180, 180, 180), 0.42, 1)
            break
        cv2.rectangle(panel, (12, y - 11), (24, y + 1), color, -1)
        cv2.rectangle(panel, (12, y - 11), (24, y + 1), (0, 0, 0), 1)
        draw_text(panel, label, (32, y), color, 0.46, 1)
        y += 18
        for detail in detail_lines:
            if y > height - 10:
                break
            draw_text(panel, detail, (32, y), (205, 210, 218), 0.38, 1)
            y += 16
        y += 8
    return panel


def append_side_panel(image_rgb: np.ndarray, panel_rgb: np.ndarray) -> np.ndarray:
    """Append a panel, padding the shorter input vertically when needed."""
    image = np.asarray(image_rgb)
    panel = np.asarray(panel_rgb)
    height = max(image.shape[0], panel.shape[0])

    def _pad(value: np.ndarray) -> np.ndarray:
        if value.shape[0] == height:
            return value
        return cv2.copyMakeBorder(
            value, 0, height - value.shape[0], 0, 0,
            cv2.BORDER_CONSTANT, value=(0, 0, 0),
        )

    return np.hstack((_pad(image), _pad(panel)))


def save_rgb_image(path: str | Path, image_rgb: np.ndarray) -> Path:
    """Save an RGB image with parent creation and explicit error checking."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB image, got {image.shape}")
    if not cv2.imwrite(str(output_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise OSError(f"failed to write image: {output_path}")
    return output_path


class RGBVideoWriter:
    """Lazy, checked MP4 writer accepting RGB frames.

    The first frame defines the video size.  Odd dimensions are padded because
    many MP4 encoders require even dimensions.  Later frames must have the same
    source shape, which catches accidental panel/layout changes early.
    """

    def __init__(self, path: str | Path, fps: float = 5.0, codec: str = "mp4v"):
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        if len(codec) != 4:
            raise ValueError("codec must be a four-character code")
        self.path = Path(path)
        self.fps = float(fps)
        self.codec = codec
        self._writer: Optional[cv2.VideoWriter] = None
        self._source_size: Optional[Tuple[int, int]] = None
        self._pad_right = 0
        self._pad_bottom = 0
        self.frames_written = 0

    def _open(self, frame_rgb: np.ndarray) -> None:
        height, width = frame_rgb.shape[:2]
        self._source_size = (width, height)
        self._pad_right = width % 2
        self._pad_bottom = height % 2
        encoded_size = (width + self._pad_right, height + self._pad_bottom)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = cv2.VideoWriter(
            str(self.path), cv2.VideoWriter_fourcc(*self.codec),
            self.fps, encoded_size,
        )
        if not self._writer.isOpened():
            self._writer.release()
            self._writer = None
            raise OSError(
                f"failed to open video writer for {self.path} "
                f"(codec={self.codec}, size={encoded_size}, fps={self.fps})"
            )

    def write(self, frame_rgb: np.ndarray) -> None:
        frame = np.asarray(frame_rgb)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB frame, got {frame.shape}")
        if frame.dtype != np.uint8:
            raise ValueError(f"expected uint8 RGB frame, got {frame.dtype}")
        if self._writer is None:
            self._open(frame)
        source_size = (frame.shape[1], frame.shape[0])
        if source_size != self._source_size:
            raise ValueError(
                f"frame size changed from {self._source_size} to {source_size}"
            )
        if self._pad_right or self._pad_bottom:
            frame = cv2.copyMakeBorder(
                frame, 0, self._pad_bottom, 0, self._pad_right,
                cv2.BORDER_CONSTANT, value=(0, 0, 0),
            )
        self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.frames_written += 1

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    def __enter__(self) -> "RGBVideoWriter":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def draw_tracked_points(
    frames: List[np.ndarray],
    tracks: List[Optional[Tuple[float, float]]],
    output_path: str,
    point_color: RGBColor = (255, 0, 0),
    point_radius: int = 5,
    trail_length: int = 10,
    fps: int = 15,
):
    """Draw a tracked point and its trail, then save an RGB video."""
    logger.info("Creating visualization video: %s", output_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output), fps=fps, codec="libx264", quality=8,
    )
    try:
        for frame_idx, (frame, point) in enumerate(zip(frames, tracks)):
            vis_frame = frame.copy()
            start = max(0, frame_idx - trail_length)
            for i in range(start, frame_idx):
                if tracks[i] is not None and tracks[i + 1] is not None:
                    pt1 = (int(tracks[i][0]), int(tracks[i][1]))
                    pt2 = (int(tracks[i + 1][0]), int(tracks[i + 1][1]))
                    alpha = (i - start) / max(trail_length, 1)
                    color = tuple(int(c * alpha) for c in point_color)
                    cv2.line(vis_frame, pt1, pt2, color, 2)
            if point is not None:
                u, v = int(point[0]), int(point[1])
                cv2.circle(vis_frame, (u, v), point_radius + 2, (255, 255, 255), 2)
                cv2.circle(vis_frame, (u, v), point_radius, point_color, -1)
                draw_text(vis_frame, f"Frame: {frame_idx}", (10, 30), scale=0.7, thickness=2)
            writer.append_data(vis_frame)
    finally:
        writer.close()
    logger.info("Video saved: %s", output)


def draw_multiple_points(
    frame: np.ndarray,
    points: List[Tuple[float, float]],
    colors: Optional[List[RGBColor]] = None,
    radius: int = 3,
) -> np.ndarray:
    """Draw multiple RGB-colored points on a copy of one frame."""
    vis_frame = frame.copy()
    if colors is None:
        colors = [(255, 0, 0)] * len(points)
    for (u, v), color in zip(points, colors):
        cv2.circle(vis_frame, (int(u), int(v)), radius, color, -1)
        cv2.circle(vis_frame, (int(u), int(v)), radius + 1, (255, 255, 255), 1)
    return vis_frame
