import hashlib
import json
import logging
import os
import random
import re
import time
import itertools
import bisect
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List, Tuple, Any
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset
from torchvision import transforms as T

import transformers

from . import data_list
from .indexed_jsonl import (
    CompositeRecordSequence,
    IndexedJsonlSequence,
    InMemoryRecordSequence,
)
from .rope2d import get_rope_index_25, get_rope_index_2, get_rope_index_3
from qwenvl.train.bridge_utils import global_rank0_print

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = 151655
VIDEO_TOKEN_INDEX = 151656
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_VIDEO_TOKEN = "<video>"

local_rank = None


class SampleContractError(ValueError):
    """A deterministic sample-contract violation that must not be retried."""


def rank0_print(*args):
    global_rank0_print(*args)


def read_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def _json_record_parts(record):
    return record if isinstance(record, list) else [record]


def _json_record_media_count(record, singular: str, plural: str) -> int:
    count = 0
    for part in _json_record_parts(record):
        values = part.get(singular) or part.get(plural) or []
        if isinstance(values, str):
            values = [values]
        count += len(values)
    return count


def _json_record_image_count(record) -> int:
    return _json_record_media_count(record, "image", "images")


def _json_record_video_count(record) -> int:
    return _json_record_media_count(record, "video", "videos")


def _json_record_placeholder_count(record) -> int:
    return sum(
        str(turn.get("value", "")).count(DEFAULT_IMAGE_TOKEN)
        for part in _json_record_parts(record)
        for turn in part.get("conversations", [])
    )


def _json_record_text_cost(record) -> int:
    """Cheap per-row token estimate used only as a sampler tie-breaker."""
    text = "\n".join(
        str(turn.get("value", "")).replace(DEFAULT_IMAGE_TOKEN, "")
        for part in _json_record_parts(record)
        for turn in part.get("conversations", [])
    )
    # Qwen's tokenizer is not one-token-per-word, especially for punctuation
    # and CJK.  Counting word/punctuation runs is deterministic and captures
    # relative text cost without tokenizing millions of rows on every rank.
    pieces = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    return max(8, len(pieces) + 8)


def _deterministic_source_seed(
    *,
    sampling_seed: int,
    dataset_name: str,
    occurrence: int,
    annotation_path: str,
) -> int:
    """Derive a process-independent RNG seed for one declared JSON source."""
    material = (
        f"{int(sampling_seed)}\0{dataset_name}\0{int(occurrence)}\0"
        f"{Path(annotation_path).expanduser().resolve()}"
    )
    return int.from_bytes(
        hashlib.sha256(material.encode("utf-8")).digest()[:8], "little"
    )


def _deterministic_sample_indices(
    population_size: int,
    sampling_rate: float,
    *,
    sampling_seed: int,
    dataset_name: str,
    occurrence: int,
    annotation_path: str,
) -> list[int]:
    """Select stable, sorted indexes without consulting global RNG state."""
    if population_size < 0:
        raise ValueError("population_size must be non-negative")
    if not 0.0 <= float(sampling_rate) <= 1.0:
        raise ValueError("sampling_rate must be in [0, 1]")
    sample_count = int(population_size * float(sampling_rate))
    source_seed = _deterministic_source_seed(
        sampling_seed=sampling_seed,
        dataset_name=dataset_name,
        occurrence=occurrence,
        annotation_path=annotation_path,
    )
    return sorted(
        random.Random(source_seed).sample(range(population_size), sample_count)
    )


def _make_abs_paths(base: Path, files: str) -> str:
    return f"{(base / files).resolve()}"


def update_processor_pixels(processor, data_args):
    logger = logging.getLogger(__name__)

    # --- Image Processor ---
    ip = processor.image_processor
    rank0_print("=== BEFORE IMAGE PROCESSOR PARAMETERS ===")
    rank0_print(f"Image min_pixels: {getattr(ip, 'min_pixels', 'N/A')}")
    rank0_print(f"Image max_pixels: {getattr(ip, 'max_pixels', 'N/A')}")
    rank0_print(f"ip.size: {ip.size}")
    rank0_print(f"Image size (shortest_edge): {ip.size.get('shortest_edge', 'N/A')}")
    rank0_print(f"Image size (longest_edge):  {ip.size.get('longest_edge', 'N/A')}")

    if hasattr(ip, "min_pixels") and hasattr(ip, "max_pixels"):
        ip.min_pixels = data_args.min_pixels
        ip.max_pixels = data_args.max_pixels
        rank0_print(f"✅ Updated image_processor min_pixels to {data_args.min_pixels}")
        rank0_print(f"✅ Updated image_processor max_pixels to {data_args.max_pixels}")

    if hasattr(ip, "size") and isinstance(ip.size, dict):
        ip.size["shortest_edge"] = data_args.min_pixels
        ip.size["longest_edge"] = data_args.max_pixels
        rank0_print(
            f"✅ Updated image_processor size['shortest_edge'] to {data_args.min_pixels}"
        )
        rank0_print(
            f"✅ Updated image_processor size['longest_edge'] to {data_args.max_pixels}"
        )

    rank0_print("=== AFTER IMAGE PROCESSOR PARAMETERS ===")
    rank0_print(f"Image min_pixels: {getattr(ip, 'min_pixels', 'N/A')}")
    rank0_print(f"Image max_pixels: {getattr(ip, 'max_pixels', 'N/A')}")
    rank0_print(f"Image size (shortest_edge): {ip.size.get('shortest_edge', 'N/A')}")
    rank0_print(f"Image size (longest_edge):  {ip.size.get('longest_edge', 'N/A')}")

    # --- Video Processor ---
    if hasattr(processor, "video_processor") and processor.video_processor is not None:
        vp = processor.video_processor
        rank0_print("\n=== BEFORE VIDEO PROCESSOR PARAMETERS ===")
        rank0_print(f"Video min_pixels: {getattr(vp, 'min_pixels', 'N/A')}")
        rank0_print(f"Video max_pixels: {getattr(vp, 'max_pixels', 'N/A')}")
        rank0_print(f"Video min_frames: {getattr(vp, 'min_frames', 'N/A')}")
        rank0_print(f"Video max_frames: {getattr(vp, 'max_frames', 'N/A')}")
        rank0_print(f"Video fps: {getattr(vp, 'fps', 'N/A')}")
        rank0_print(
            f"Video size (shortest_edge): {vp.size.get('shortest_edge', 'N/A')}"
        )
        rank0_print(f"Video size (longest_edge):  {vp.size.get('longest_edge', 'N/A')}")

        if hasattr(vp, "min_pixels") and hasattr(vp, "max_pixels"):
            vp.min_pixels = data_args.video_min_pixels
            vp.max_pixels = data_args.video_max_pixels
            rank0_print(
                f"✅ Updated Qwen2-VL video_processor min_pixels to {data_args.video_min_pixels}"
            )
            rank0_print(
                f"✅ Updated Qwen2-VL video_processor max_pixels to {data_args.video_max_pixels}"
            )

        if hasattr(vp, "min_frames") and hasattr(vp, "max_frames"):
            vp.min_frames = data_args.video_min_frames
            vp.max_frames = data_args.video_max_frames
            rank0_print(
                f"✅ Updated video_processor min_frames to {data_args.video_min_frames}"
            )
            rank0_print(
                f"✅ Updated video_processor max_frames to {data_args.video_max_frames}"
            )

        if hasattr(vp, "fps"):
            vp.fps = data_args.video_fps
            rank0_print(f"✅ Updated video_processor fps to {data_args.video_fps}")

        if hasattr(vp, "size") and isinstance(vp.size, dict):
            vp.size["shortest_edge"] = data_args.video_min_pixels
            vp.size["longest_edge"] = data_args.video_max_pixels
            rank0_print(
                f"✅ Updated Video size (shortest_edge): {vp.size.get('shortest_edge', 'N/A')}"
            )
            rank0_print(
                f"✅ Updated Video size (longest_edge):  {vp.size.get('longest_edge', 'N/A')}"
            )

        rank0_print("=== AFTER VIDEO PROCESSOR PARAMETERS ===")
        rank0_print(f"Video min_pixels: {getattr(vp, 'min_pixels', 'N/A')}")
        rank0_print(f"Video max_pixels: {getattr(vp, 'max_pixels', 'N/A')}")
        rank0_print(f"Video min_frames: {getattr(vp, 'min_frames', 'N/A')}")
        rank0_print(f"Video max_frames: {getattr(vp, 'max_frames', 'N/A')}")
        rank0_print(f"Video fps: {getattr(vp, 'fps', 'N/A')}")
        rank0_print(
            f"Video size (shortest_edge): {vp.size.get('shortest_edge', 'N/A')}"
        )
        rank0_print(f"Video size (longest_edge):  {vp.size.get('longest_edge', 'N/A')}")

    return processor


def _resolve_image_inputs(
    item: Dict[str, Any],
    base_path: Path,
    images: List[str],
) -> List[Any]:
    """Resolve ordinary paths or materialize images from a stored-ZIP index."""

    archive_index = item.get("_spavla_image_archive_index")
    if not archive_index:
        resolved = [_make_abs_paths(base_path, image) for image in images]
    else:
        index_path = Path(str(archive_index)).expanduser()
        if not index_path.is_absolute():
            index_path = base_path / index_path
        from .zip_image_store import get_zip_image_store

        store = get_zip_image_store(index_path)
        resolved = [store.open_pil(image) for image in images]

    # SPAR publishes unmodified source images plus 0--1000-relative marker
    # metadata.  Its official loader draws those markers per QA row; silently
    # feeding the raw JPEG makes prompts such as "red point" visually invalid.
    from .spar_markers import is_spar_record, render_spar_markers

    if is_spar_record(item):
        return render_spar_markers(item, resolved)
    return resolved


def _build_messages(
    item: Dict[str, Any],
    base_path: Path,
) -> Tuple[List[Dict[str, Any]], List[Any], List[str]]:
    # Extract and normalize images and videos
    images = item.get("image") or item.get("images") or []
    if isinstance(images, str):
        images = [images]

    videos = item.get("video") or item.get("videos") or []
    if isinstance(videos, str):
        videos = [videos]

    # Collect all raw image/video paths for VGGT
    raw_image_inputs = _resolve_image_inputs(item, base_path, images)
    raw_video_paths = [_make_abs_paths(base_path, vid) for vid in videos]

    # Keep the stored catalog immutable while canonicalizing SPAR's textual
    # marker references for the actual training prompt.
    from .spar_markers import is_spar_record, normalize_spar_prompt_record

    if is_spar_record(item):
        item = normalize_spar_prompt_record(item)

    # VST depth-comparison prompts carry absolute-pixel bbox_2d values.  Use
    # the original decoded image dimensions to convert them to Qwen's
    # relative-1000 registered box tokens before tokenization.  This is done
    # before the shared Qwen/VGGT resize, so the visual region is invariant.
    from .vst_bbox import normalize_vst_bbox_record

    item, _ = normalize_vst_bbox_record(item, raw_image_inputs)

    # SenseNova uses 0--1 float arrays for grounding and correspondence boxes.
    # They are already resolution-independent; only the serialization needs
    # conversion to Qwen's registered box tokens.
    from .sensenova_bbox import normalize_sensenova_bbox_record

    item, _ = normalize_sensenova_bbox_record(item)

    # Qwen processors accept either filesystem paths or in-memory PIL images.
    # ZIP-backed inputs are decoded once here and then reused by Qwen + VGGT.
    image_pool = [
        {"type": "image", "image": image_input}
        for image_input in raw_image_inputs
    ]
    video_pool = [
        {"type": "video", "video": _make_abs_paths(base_path, vid)} for vid in videos
    ]

    messages = []
    for turn in item["conversations"]:
        role = "user" if turn["from"] == "human" else "assistant"
        text: str = turn["value"]

        if role == "user":
            content = []
            # Split text by <image> or <video> placeholders while keeping delimiters
            text_parts = re.split(r"(<image>|<video>)", text)

            for seg in text_parts:
                if seg == "<image>":
                    if not image_pool:
                        raise ValueError(
                            "Number of <image> placeholders exceeds the number of provided images"
                        )
                    content.append(image_pool.pop(0))
                elif seg == "<video>":
                    if not video_pool:
                        raise ValueError(
                            "Number of <video> placeholders exceeds the number of provided videos"
                        )
                    content.append(video_pool.pop(0))
                elif seg.strip():
                    content.append({"type": "text", "text": seg.strip()})

            messages.append({"role": role, "content": content})
        else:
            # Assistant messages contain only text
            messages.append({"role": role, "content": [{"type": "text", "text": text}]})

    # Check for unused media files
    if image_pool:
        raise ValueError(
            f"{len(image_pool)} image(s) remain unused (not consumed by placeholders)"
        )
    if video_pool:
        raise ValueError(
            f"{len(video_pool)} video(s) remain unused (not consumed by placeholders)"
        )

    return messages, raw_image_inputs, raw_video_paths


def _load_vggt_images(image_paths: List[str], video_paths: List[str], vggt_image_size: int = 518) -> torch.Tensor:
    """Load raw images and resize to vggt_image_size for VGGT encoder."""
    from PIL import Image

    transform = T.Compose([
        T.Resize((vggt_image_size, vggt_image_size)),
        T.ToTensor(),  # [0, 255] -> [0, 1]
    ])

    frames = []
    for path in image_paths:
        try:
            img = Image.open(path).convert("RGB")
            frames.append(transform(img))
        except Exception as e:
            print(f"Warning: failed to load image {path} for VGGT: {e}")

    for path in video_paths:
        try:
            import decord
            vr = decord.VideoReader(path)
            # Sample a few frames uniformly
            total = len(vr)
            indices = list(range(0, total, max(1, total // 8)))[:8]
            for idx in indices:
                frame = Image.fromarray(vr[idx].asnumpy()).convert("RGB")
                frames.append(transform(frame))
        except Exception as e:
            print(f"Warning: failed to load video {path} for VGGT: {e}")

    if len(frames) == 0:
        return None
    return torch.stack(frames, dim=0)  # (S, 3, H, W)


def _load_aligned_images(image_paths: List[Any], video_paths: List[str],
                         vggt_target_width: int = 518) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int, int]]]:
    """Load images, produce aligned VGGT and Qwen inputs with 1-1 token alignment.

    VGGT: resize mode (nominal width 518; the even merged grid yields 504)
    Qwen: same image scaled by 16/14, producing identical patch grids

    Key formula: VGGT image (H_14, W_14) -> Qwen image (H_14*16/14, W_14*16/14).
    Since H_14 is a multiple of 14, H_14*16/14 = (H_14/14)*16 is always an integer multiple of 16.
    Both produce grid (H_14/14, W_14/14).

    Returns:
        vggt_images: (S, 3, H_14, W_14) for VGGT encoder
        qwen_images: (S, 3, H_16, W_16) for Qwen ViT (bypass processor resize)
        grid_thw_per_image: list of (t, gh, gw) for each image
    """
    from PIL import Image

    vggt_frames = []
    qwen_frames = []
    grid_thw_list = []

    def _process_pil_image(img: Image.Image):
        """Process a single PIL image into aligned VGGT and Qwen tensors."""
        w_orig, h_orig = img.size
        gh, gw = aligned_image_grid_hw(
            w_orig, h_orig, vggt_target_width=vggt_target_width
        )

        # Recompute pixel dimensions after trimming
        H_14 = gh * 14
        W_14 = gw * 14

        # Step 4: Resize the full original image directly to VGGT dimensions.
        # No 518-pixel intermediate image is created and no valid content is cropped.
        img_resized = img.resize((W_14, H_14), Image.BILINEAR)
        vggt_tensor = T.ToTensor()(img_resized)  # (3, H_14, W_14), [0, 1]

        # Step 5: Compute Qwen dimensions (scale by 16/14)
        H_16 = gh * 16
        W_16 = gw * 16

        # Step 6: Resize to Qwen dimensions
        qwen_tensor = torch.nn.functional.interpolate(
            vggt_tensor.unsqueeze(0), size=(H_16, W_16), mode='bilinear', align_corners=False
        ).squeeze(0)  # (3, H_16, W_16)

        # Normalize qwen_tensor to match Qwen processor normalization
        # Qwen3-VL preprocessor_config.json: image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]
        qwen_mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
        qwen_std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
        qwen_tensor = (qwen_tensor - qwen_mean) / qwen_std

        return vggt_tensor, qwen_tensor, (1, gh, gw)

    for path in image_paths:
        try:
            if isinstance(path, Image.Image):
                img = path.convert("RGB")
            else:
                with Image.open(path) as opened:
                    img = opened.convert("RGB")
            vggt_t, qwen_t, grid_thw = _process_pil_image(img)
            vggt_frames.append(vggt_t)
            qwen_frames.append(qwen_t)
            grid_thw_list.append(grid_thw)
        except Exception as e:
            print(f"Warning: failed to load image {path} for aligned loading: {e}")

    for path in video_paths:
        try:
            import decord
            vr = decord.VideoReader(path)
            total = len(vr)
            indices = list(range(0, total, max(1, total // 8)))[:8]
            for idx in indices:
                frame = Image.fromarray(vr[idx].asnumpy()).convert("RGB")
                vggt_t, qwen_t, grid_thw = _process_pil_image(frame)
                vggt_frames.append(vggt_t)
                qwen_frames.append(qwen_t)
                grid_thw_list.append(grid_thw)
        except Exception as e:
            print(f"Warning: failed to load video {path} for aligned loading: {e}")

    if len(vggt_frames) == 0:
        return None, None, []

    # Pad VGGT frames to the same (max_H, max_W) for batching
    # Different images may have different H_14 (width is fixed at W_14=vggt_target_width trimmed to even)
    max_h = max(f.shape[1] for f in vggt_frames)
    max_w = max(f.shape[2] for f in vggt_frames)
    padded_vggt = []
    for f in vggt_frames:
        pad_h = max_h - f.shape[1]
        pad_w = max_w - f.shape[2]
        if pad_h > 0 or pad_w > 0:
            f = torch.nn.functional.pad(f, (0, pad_w, 0, pad_h), value=0.0)
        padded_vggt.append(f)
    vggt_images = torch.stack(padded_vggt, dim=0)  # (S, 3, max_H, max_W)
    # qwen_frames may have different sizes; we keep them as a list
    # and will handle padding/concatenation in the caller
    return vggt_images, qwen_frames, grid_thw_list


def aligned_image_grid_hw(
    width: int,
    height: int,
    *,
    vggt_target_width: int = 518,
) -> Tuple[int, int]:
    """Return the exact legacy VGGT/Qwen-aligned patch grid for an image.

    SpaVLA preserves aspect ratio at a nominal 518-pixel VGGT width, then
    trims both 14-pixel patch dimensions to an even grid for Qwen's 2x2
    spatial merge.  The default therefore has ``gw=36`` and an actual
    504-pixel width.  Keeping this arithmetic in one helper lets offline data
    gates predict the exact number of visual tokens without loading tensors or
    changing the established resize path.
    """

    width = int(width)
    height = int(height)
    target_width = int(vggt_target_width)
    if width <= 0 or height <= 0 or target_width <= 0:
        raise ValueError(
            "image width, height, and vggt_target_width must all be positive"
        )
    height_14 = round(height * target_width / width / 14) * 14
    height_14 = max(height_14, 14)
    gh = max(((height_14 // 14) // 2) * 2, 2)
    gw = max(((target_width // 14) // 2) * 2, 2)
    return gh, gw


def aligned_image_visual_tokens(
    width: int,
    height: int,
    *,
    vggt_target_width: int = 518,
    spatial_merge_size: int = 2,
) -> int:
    """Return the exact Qwen visual-token count produced by aligned loading."""

    merge = int(spatial_merge_size)
    if merge <= 0:
        raise ValueError("spatial_merge_size must be positive")
    gh, gw = aligned_image_grid_hw(
        width, height, vggt_target_width=vggt_target_width
    )
    if gh % merge or gw % merge:
        raise ValueError(
            f"aligned grid {(gh, gw)} is not divisible by merge size {merge}"
        )
    return (gh // merge) * (gw // merge)


def _process_single_pil_image(img, vggt_target_width: int = 518):
    """Process a single PIL image into aligned VGGT and Qwen tensors.

    Standalone version of the nested _process_pil_image for reuse by
    LeRobot adapter and other callers that already have PIL images.

    Returns:
        vggt_tensor: (3, H_14, W_14) float32 in [0, 1]
        qwen_tensor: (3, H_16, W_16) float32, Qwen-normalized
        grid_thw: (t, gh, gw) tuple
    """
    from PIL import Image as PILImage

    w_orig, h_orig = img.size
    gh, gw = aligned_image_grid_hw(
        w_orig, h_orig, vggt_target_width=vggt_target_width
    )
    H_14 = gh * 14
    W_14 = gw * 14

    img_resized = img.resize((W_14, H_14), PILImage.BILINEAR)
    vggt_tensor = T.ToTensor()(img_resized)

    H_16 = gh * 16
    W_16 = gw * 16
    qwen_tensor = torch.nn.functional.interpolate(
        vggt_tensor.unsqueeze(0), size=(H_16, W_16), mode='bilinear', align_corners=False
    ).squeeze(0)

    qwen_mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    qwen_std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    qwen_tensor = (qwen_tensor - qwen_mean) / qwen_std

    return vggt_tensor, qwen_tensor, (1, gh, gw)


def load_aligned_images_from_pil(
    pil_images: List,
    vggt_target_width: int = 518,
) -> Tuple[Optional[torch.Tensor], List[torch.Tensor], List[Tuple[int, int, int]]]:
    """Produce aligned VGGT + Qwen tensors from a list of PIL images.

    This is the standalone equivalent of _load_aligned_images() but takes
    PIL images directly instead of file paths.

    Returns:
        vggt_images: (S, 3, max_H14, max_W14) padded, or None
        qwen_frames: list of (3, H_16, W_16) tensors
        grid_thw_list: list of (t, gh, gw) tuples
    """
    from PIL import Image

    vggt_frames = []
    qwen_frames = []
    grid_thw_list = []

    for img in pil_images:
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img).convert("RGB")
        else:
            img = img.convert("RGB")
        try:
            vggt_t, qwen_t, grid_thw = _process_single_pil_image(img, vggt_target_width)
            vggt_frames.append(vggt_t)
            qwen_frames.append(qwen_t)
            grid_thw_list.append(grid_thw)
        except Exception as e:
            print(f"Warning: failed to process PIL image for aligned loading: {e}")

    if len(vggt_frames) == 0:
        return None, [], []

    max_h = max(f.shape[1] for f in vggt_frames)
    max_w = max(f.shape[2] for f in vggt_frames)
    padded_vggt = []
    for f in vggt_frames:
        pad_h = max_h - f.shape[1]
        pad_w = max_w - f.shape[2]
        if pad_h > 0 or pad_w > 0:
            f = torch.nn.functional.pad(f, (0, pad_w, 0, pad_h), value=0.0)
        padded_vggt.append(f)
    vggt_images = torch.stack(padded_vggt, dim=0)

    return vggt_images, qwen_frames, grid_thw_list


def _load_vggt_aligned_from_grid(image_paths: List[str], video_paths: List[str],
                                  image_grid_thw: torch.Tensor,
                                  video_grid_thw: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load images and resize to VGGT-aligned sizes based on processor's grid.

    For each image with processor grid (t, gh, gw), produce VGGT input of size (gh*14, gw*14).
    This guarantees the VGGT patch grid matches the Qwen patch grid exactly.

    Args:
        image_paths: list of image file paths
        video_paths: list of video file paths
        image_grid_thw: (N_img, 3) tensor of (t, gh, gw) from the Qwen processor for images
        video_grid_thw: (N_vid, 3) tensor of (t, gh, gw) from the Qwen processor for videos

    Returns:
        vggt_images: (S, 3, max_H14, max_W14) padded VGGT input tensors (images first, then video frames)
        vggt_grid_hw: (S, 2) tensor of (gh, gw) per frame
        n_image_frames: int — number of image frames (for splitting image/video in model)
    """
    from PIL import Image

    image_frames = []
    image_grid_hw_list = []
    video_frames = []
    video_grid_hw_list = []

    # Process images using image_grid_thw
    img_grid_idx = 0
    for path in image_paths:
        try:
            img = Image.open(path).convert("RGB")
            if image_grid_thw is not None and img_grid_idx < len(image_grid_thw):
                t, gh, gw = image_grid_thw[img_grid_idx].tolist()
                img_grid_idx += 1
                H_14 = int(gh) * 14
                W_14 = int(gw) * 14
                img_resized = img.resize((W_14, H_14), Image.BILINEAR)
                tensor = T.ToTensor()(img_resized)  # (3, H_14, W_14), [0,1]
                image_frames.append(tensor)
                image_grid_hw_list.append((int(gh), int(gw)))
        except Exception as e:
            print(f"Warning: failed to load image {path} for VGGT aligned: {e}")
            if image_grid_thw is not None and img_grid_idx < len(image_grid_thw):
                img_grid_idx += 1

    # Process videos using video_grid_thw
    vid_grid_idx = 0
    for path in video_paths:
        try:
            import decord
            vr = decord.VideoReader(path)
            total = len(vr)
            indices = list(range(0, total, max(1, total // 8)))[:8]
            for idx in indices:
                frame = Image.fromarray(vr[idx].asnumpy()).convert("RGB")
                if video_grid_thw is not None and vid_grid_idx < len(video_grid_thw):
                    t, gh, gw = video_grid_thw[vid_grid_idx].tolist()
                    vid_grid_idx += 1
                    H_14 = int(gh) * 14
                    W_14 = int(gw) * 14
                    frame_resized = frame.resize((W_14, H_14), Image.BILINEAR)
                    tensor = T.ToTensor()(frame_resized)
                    video_frames.append(tensor)
                    video_grid_hw_list.append((int(gh), int(gw)))
        except Exception as e:
            print(f"Warning: failed to load video {path} for VGGT aligned: {e}")

    all_frames = image_frames + video_frames
    all_grid_hw = image_grid_hw_list + video_grid_hw_list

    if len(all_frames) == 0:
        return None, None, 0

    # Pad to uniform size for batching
    max_h = max(f.shape[1] for f in all_frames)
    max_w = max(f.shape[2] for f in all_frames)
    padded = []
    for f in all_frames:
        pad_h = max_h - f.shape[1]
        pad_w = max_w - f.shape[2]
        if pad_h > 0 or pad_w > 0:
            f = torch.nn.functional.pad(f, (0, pad_w, 0, pad_h), value=0.0)
        padded.append(f)

    vggt_images = torch.stack(padded, dim=0)  # (S, 3, max_H14, max_W14)
    vggt_grid_hw = torch.tensor(all_grid_hw, dtype=torch.long)  # (S, 2)
    return vggt_images, vggt_grid_hw, len(image_frames)


def preprocess_qwen_visual(
    sources,
    processor,
) -> Dict:
    if len(sources) != 1:
        raise ValueError(f"Expected 1 source, got {len(sources)}")

    source = sources[0]
    base_path = Path(source.get("data_path", ""))
    messages, raw_image_paths, raw_video_paths = _build_messages(source, base_path)

    # Step 1: Load aligned images (VGGT-dominant, max edge 518)
    # Returns VGGT images + Qwen images + unified grid
    vggt_images, qwen_image_tensors, grid_thw_list = _load_aligned_images(
        raw_image_paths, raw_video_paths
    )

    has_visual = vggt_images is not None and len(qwen_image_tensors) > 0

    # Step 2: Call processor for tokenization
    full_result = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt"
    )

    if has_visual:
        # Step 3: Build our own pixel_values and image_grid_thw matching the VGGT grid
        # Then fix input_ids to have the correct number of image_pad tokens
        patch_size = 16
        temporal_patch_size = 2
        merge_size = 2

        all_patches = []
        all_grid_thw = []
        for qwen_t, (t, gh, gw) in zip(qwen_image_tensors, grid_thw_list):
            # qwen_t: (3, gh*16, gw*16)
            C, H, W = qwen_t.shape
            # Duplicate frame for temporal_patch_size=2
            img_expanded = qwen_t.unsqueeze(0).expand(temporal_patch_size, -1, -1, -1)  # (2, 3, H, W)

            # Reshape into patches following Conv3d(kernel=(2,16,16), stride=(2,16,16))
            # then reorder to merge-block order (matching Qwen ViT's patch_embed + merger)
            merged_h = gh // merge_size
            merged_w = gw // merge_size
            patches = img_expanded.reshape(
                1, temporal_patch_size, C, merged_h, merge_size, patch_size, merged_w, merge_size, patch_size
            )
            # target order: (1, merged_h, merged_w, merge_h, merge_w, C, tp, ps, ps)
            patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
            patches = patches.reshape(-1, temporal_patch_size * C * patch_size * patch_size)

            all_patches.append(patches)
            all_grid_thw.append(torch.tensor([[t, gh, gw]], dtype=torch.long))

        our_pixel_values = torch.cat(all_patches, dim=0)
        our_image_grid_thw = torch.cat(all_grid_thw, dim=0)

        # Step 4: Fix input_ids — replace processor's image_pad count with ours
        # Processor's token count per image: from processor's image_grid_thw
        # Our token count per image: t * (gh/merge) * (gw/merge)
        input_ids = full_result["input_ids"]
        if isinstance(input_ids, list):
            input_ids = torch.tensor(input_ids).unsqueeze(0)

        our_tokens_per_image = [
            int(t * (gh // merge_size) * (gw // merge_size))
            for (t, gh, gw) in grid_thw_list
        ]

        # Rebuild input_ids: find each contiguous run of IMAGE_TOKEN_INDEX and replace
        ids_list = input_ids[0].tolist()
        new_ids = []
        img_idx = 0
        i = 0
        while i < len(ids_list):
            if ids_list[i] == IMAGE_TOKEN_INDEX:
                # Count consecutive image tokens (processor's count)
                j = i
                while j < len(ids_list) and ids_list[j] == IMAGE_TOKEN_INDEX:
                    j += 1
                # Replace with our count
                if img_idx < len(our_tokens_per_image):
                    new_ids.extend([IMAGE_TOKEN_INDEX] * our_tokens_per_image[img_idx])
                    img_idx += 1
                else:
                    # Shouldn't happen, but keep original
                    new_ids.extend([IMAGE_TOKEN_INDEX] * (j - i))
                i = j
            else:
                new_ids.append(ids_list[i])
                i += 1

        input_ids = torch.tensor([new_ids], dtype=torch.long)

        full_result["pixel_values"] = our_pixel_values
        full_result["image_grid_thw"] = our_image_grid_thw
        full_result["vggt_images"] = vggt_images
        full_result["vggt_grid_hw"] = torch.tensor(
            [(gh, gw) for (_, gh, gw) in grid_thw_list], dtype=torch.long
        )
        full_result["vggt_n_image_frames"] = torch.tensor(
            [len(raw_image_paths)], dtype=torch.long
        )
    else:
        # VGGT loading failed for all images — remove processor's visual data
        # to prevent image_grid_thw vs vggt_grid_hw count mismatch in collator
        full_result.pop("pixel_values", None)
        full_result.pop("image_grid_thw", None)
        full_result.pop("pixel_values_videos", None)
        full_result.pop("video_grid_thw", None)
        input_ids = full_result["input_ids"]
        if isinstance(input_ids, list):
            input_ids = torch.tensor(input_ids).unsqueeze(0)
        # Strip image/video tokens from input_ids since we removed visual data
        mask = (input_ids != IMAGE_TOKEN_INDEX) & (input_ids != VIDEO_TOKEN_INDEX)
        input_ids = input_ids[mask].unsqueeze(0)

    labels = torch.full_like(input_ids, IGNORE_INDEX)

    input_ids_flat = input_ids[0].tolist()
    L = len(input_ids_flat)
    pos = 0
    n_labeled_tokens = 0
    while pos < L:
        if input_ids_flat[pos] == 77091:
            ans_start = pos + 2
            ans_end = ans_start
            while ans_end < L and input_ids_flat[ans_end] != 151645:
                ans_end += 1
            if ans_end < L:
                labels[0, ans_start : ans_end + 2] = input_ids[
                    0, ans_start : ans_end + 2
                ]
                n_labeled_tokens += (ans_end + 2 - ans_start)
                pos = ans_end
        pos += 1

    if n_labeled_tokens == 0:
        print(f"[WARNING] Sample has 0 labeled tokens (all labels=-100), "
              f"seq_len={L}, data_path={sources[0].get('data_path', 'N/A')}, "
              f"first 10 ids={input_ids_flat[:10]}")

    full_result["labels"] = labels
    full_result["input_ids"] = input_ids
    return full_result


class LazySupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, processor, data_args,
                 action_expert=False, max_action_dim=32,
                 max_state_dim=32, n_action_steps=16):
        super(LazySupervisedDataset, self).__init__()
        self.action_expert = action_expert
        self.max_action_dim = max_action_dim
        self.max_state_dim = max_state_dim
        self.n_action_steps = n_action_steps

        dataset = data_args.dataset_use.split(",")
        dataset_list = data_list(dataset)
        rank0_print(f"Loading datasets: {dataset_list}")
        self.video_max_total_pixels = getattr(
            data_args, "video_max_total_pixels", 1664 * 28 * 28
        )
        self.video_min_total_pixels = getattr(
            data_args, "video_min_total_pixels", 256 * 28 * 28
        )
        self.model_type = data_args.model_type
        if data_args.model_type == "qwen3vl":
            self.get_rope_index = get_rope_index_3
        elif data_args.model_type == "qwen2.5vl":
            self.get_rope_index = get_rope_index_25
        elif data_args.model_type == "qwen2vl":
            self.get_rope_index = get_rope_index_2
        else:
            raise ValueError(f"model_type: {data_args.model_type} not supported")

        record_sequences = []
        dataset_names = []
        source_summaries = []
        max_images = int(getattr(data_args, "max_images", 0) or 0)
        sampling_seed = int(getattr(data_args, "dataset_sampling_seed", 0) or 0)

        for source_id, data in enumerate(dataset_list):
            dataset_name = str(data.get("name", f"json_source_{source_id}"))
            occurrence = int(data.get("occurrence", 0))
            image_archive_index = data.get("image_archive_index")
            if image_archive_index:
                image_archive_index_path = Path(str(image_archive_index)).expanduser()
                if not image_archive_index_path.is_absolute():
                    image_archive_index_path = (
                        Path(data["data_path"]) / image_archive_index_path
                    )
                image_archive_index = str(image_archive_index_path.resolve())
            display_name = (
                dataset_name if occurrence == 0
                else f"{dataset_name}#{occurrence + 1}"
            )
            dataset_names.append(display_name)
            indexed_manifest = data.get("indexed_manifest")
            if indexed_manifest:
                if float(data.get("sampling_rate", 1.0)) != 1.0:
                    raise ValueError(
                        f"indexed source {display_name} already has an exact "
                        "exposure schedule and cannot use a % sampling suffix"
                    )
                if data_args.data_packing:
                    raise ValueError(
                        "indexed VQA catalogs require data_packing=False; their "
                        "exposure and per-row cost arrays are already explicit"
                    )
                indexed = IndexedJsonlSequence(
                    indexed_manifest,
                    dataset_id=source_id,
                    dataset_name=display_name,
                    formal_gate_path=data.get("formal_gate"),
                    vst_bbox_canvas_index=data.get("vst_bbox_canvas_index"),
                    visual_cost_manifest_path=data.get("visual_cost_manifest"),
                    require_visual_costs=bool(data.get("visual_cost_manifest")),
                )
                if max_images > 0 and len(indexed) and int(indexed.image_counts.max()) > max_images:
                    raise ValueError(
                        f"indexed source {display_name} contains "
                        f"{int(indexed.image_counts.max())}-image rows but "
                        f"--max_images={max_images}; rebuild the catalog"
                    )
                record_sequences.append(indexed)
                manifest = indexed.manifest
                source_summary = {
                    "dataset_name": display_name,
                    "indexed_manifest": str(Path(indexed_manifest).expanduser().resolve()),
                    "annotation_path": str(Path(indexed_manifest).expanduser().resolve()),
                    "data_path": str(indexed.media_root),
                    "sampling_rate": 1.0,
                    "dataset_sampling_seed": sampling_seed,
                    "selection_sha256": hashlib.sha256(
                        Path(indexed_manifest).read_bytes()
                    ).hexdigest(),
                    "counts": {
                        "source": int(manifest.get("unique_rows", len(indexed))),
                        "eligible_before_sampling": int(
                            manifest.get("unique_rows", len(indexed))
                        ),
                        "selected": len(indexed),
                        "dropped_over_max_images": 0,
                        "dropped_video": 0,
                    },
                    "max_images": max_images,
                    "capabilities": {
                        name: {
                            "unique_rows": int(
                                values.get(
                                    "unique_rows",
                                    values.get("unique_option_variants", 0),
                                )
                            ),
                            "target_exposures": int(values["target_exposures"]),
                        }
                        for name, values in manifest["capabilities"].items()
                    },
                }
                if indexed.image_archive_index is not None:
                    source_summary["image_archive_index"] = str(
                        indexed.image_archive_index
                    )
                if indexed.formal_gate_path is not None:
                    source_summary["formal_gate"] = {
                        "path": str(indexed.formal_gate_path),
                        "sha256": hashlib.sha256(
                            indexed.formal_gate_path.read_bytes()
                        ).hexdigest(),
                        "contract": indexed.formal_gate["contract"],
                    }
                if indexed.vst_bbox_canvas_index is not None:
                    source_summary["vst_bbox_canvas_index"] = {
                        "path": str(indexed.vst_bbox_canvas_index),
                        "sha256": hashlib.sha256(
                            indexed.vst_bbox_canvas_index.read_bytes()
                        ).hexdigest(),
                    }
                if indexed.visual_cost_manifest_path is not None:
                    source_summary["visual_cost_manifest"] = {
                        "path": str(indexed.visual_cost_manifest_path),
                        "sha256": hashlib.sha256(
                            indexed.visual_cost_manifest_path.read_bytes()
                        ).hexdigest(),
                        "contract": indexed.visual_cost_manifest["contract"],
                    }
                source_summaries.append(source_summary)
                rank0_print(
                    f"indexed source {display_name}: "
                    f"{manifest.get('unique_rows', 'unknown')} unique rows, "
                    f"{len(indexed)} exact exposures"
                )
                continue
            file_format = data["annotation_path"].split(".")[-1]
            if file_format == "jsonl":
                annotations = read_jsonl(data["annotation_path"])
            else:
                annotations = json.load(open(data["annotation_path"], "r"))

            original_count = len(annotations)
            eligible = []
            dropped_images = 0
            dropped_video = 0
            for annotation in annotations:
                image_count = _json_record_image_count(annotation)
                if max_images > 0 and image_count > max_images:
                    dropped_images += 1
                    continue
                if _json_record_video_count(annotation) > 0:
                    dropped_video += 1
                    continue
                eligible.append(annotation)

            sampling_rate = data.get("sampling_rate", 1.0)
            if sampling_rate < 1.0:
                source_seed = _deterministic_source_seed(
                    sampling_seed=sampling_seed,
                    dataset_name=dataset_name,
                    occurrence=occurrence,
                    annotation_path=data["annotation_path"],
                )
                selected_indices = _deterministic_sample_indices(
                    len(eligible),
                    sampling_rate,
                    sampling_seed=sampling_seed,
                    dataset_name=dataset_name,
                    occurrence=occurrence,
                    annotation_path=data["annotation_path"],
                )
                annotations = [eligible[index] for index in selected_indices]
                rank0_print(
                    f"sampling {len(annotations)} deterministic examples from "
                    f"dataset {display_name} (seed={source_seed})"
                )
            elif sampling_rate > 1.0:
                repeat_times = int(sampling_rate)
                if float(repeat_times) != float(sampling_rate):
                    raise ValueError(
                        "sampling rates above 1 must be whole-number repeats, "
                        f"got {sampling_rate} for {display_name}"
                    )
                selected_indices = list(
                    itertools.chain.from_iterable(
                        range(len(eligible)) for _ in range(repeat_times)
                    )
                )
                annotations = eligible * repeat_times
                rank0_print(
                    f"repeating dataset {repeat_times}x: {len(eligible)} → "
                    f"{len(annotations)} examples"
                )
            else:
                selected_indices = range(len(eligible))
                annotations = eligible
                rank0_print(f"dataset name: {display_name}")

            selection_hash = hashlib.sha256()
            for selected_index in selected_indices:
                selection_hash.update(int(selected_index).to_bytes(8, "little"))

            for ann in annotations:
                if isinstance(ann, list):
                    for sub_ann in ann:
                        sub_ann["data_path"] = data["data_path"]
                        sub_ann["_spavla_dataset_id"] = source_id
                        sub_ann["_spavla_dataset_name"] = display_name
                        if image_archive_index:
                            sub_ann["_spavla_image_archive_index"] = (
                                image_archive_index
                            )
                else:
                    ann["data_path"] = data["data_path"]
                    ann["_spavla_dataset_id"] = source_id
                    ann["_spavla_dataset_name"] = display_name
                    if image_archive_index:
                        ann["_spavla_image_archive_index"] = image_archive_index
            record_sequences.append(
                InMemoryRecordSequence(
                    annotations,
                    image_count_fn=lambda record: (
                        _json_record_image_count(record)
                        + _json_record_video_count(record) * 8
                    ),
                    text_cost_fn=_json_record_text_cost,
                )
            )
            source_summary = {
                "dataset_name": display_name,
                "annotation_path": str(Path(data["annotation_path"]).resolve()),
                "data_path": str(Path(data["data_path"]).resolve()),
                "sampling_rate": float(sampling_rate),
                "dataset_sampling_seed": sampling_seed,
                "selection_sha256": selection_hash.hexdigest(),
                "counts": {
                    "source": original_count,
                    "eligible_before_sampling": len(eligible),
                    "selected": len(annotations),
                    "dropped_over_max_images": dropped_images,
                    "dropped_video": dropped_video,
                },
                "max_images": max_images,
            }
            if image_archive_index:
                source_summary["image_archive_index"] = image_archive_index
            source_summaries.append(source_summary)
            rank0_print(
                f"source {display_name}: {original_count} rows, "
                f"{dropped_images} over max_images, {dropped_video} video, "
                f"{len(annotations)} selected"
            )

        # Formal indexed VQA uses its fingerprinted visual-cost v2 schedule to
        # reject a whole multi-image sample when any raw frame falls outside
        # H/W in [1/3, 3]. Ordinary in-memory sources retain their own catalog
        # contracts; no runtime crop silently changes model inputs here.
        list_data_dict = CompositeRecordSequence(record_sequences)
        rank0_print(f"Total training samples: {len(list_data_dict)}")


        rank0_print("Formatting inputs...Skip in lazy mode")
        processor = update_processor_pixels(processor, data_args)
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.data_args = data_args
        self.merge_size = getattr(processor.image_processor, "merge_size", 2)
        self.list_data_dict = list_data_dict
        self.dataset_names = dataset_names
        self.source_summaries = source_summaries
        self.strict_sample_contract = bool(
            getattr(data_args, "strict_sample_contract", False)
        )
        self.sample_replacement_attempts = max(
            0, int(getattr(data_args, "sample_replacement_attempts", 0) or 0)
        )
        self.sample_replacement_abort_rate = float(
            getattr(data_args, "sample_replacement_abort_rate", 0.0) or 0.0
        )
        self.sample_replacement_abort_after = max(
            0, int(getattr(data_args, "sample_replacement_abort_after", 0) or 0)
        )
        if not 0.0 <= self.sample_replacement_abort_rate <= 1.0:
            raise ValueError("sample_replacement_abort_rate must be in [0, 1]")
        self._sample_replacement_stats = Counter()

        if data_args.data_packing:
            self.item_fn = self._get_packed_item
        else:
            self.item_fn = self._get_item

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def image_counts(self):
        """Return per-sample image count for sampler grouping (cached)."""
        if not hasattr(self, '_image_counts'):
            self._image_counts = self.list_data_dict.image_counts
        return self._image_counts

    @property
    def action_counts(self):
        """JSON/JSONL VQA rows carry no continuous-action supervision."""
        if not hasattr(self, "_action_counts"):
            self._action_counts = np.zeros(len(self), dtype=np.uint8)
        return self._action_counts

    @property
    def lengths(self):
        """Approximate token length per sample, for secondary length grouping.

        Deliberately not image_counts: the LeRobot adapter reports lengths on a
        token scale.  Text cost is derived per row rather than using the old
        constant +50, so long VQA questions remain more expensive than short
        robot instructions among rows with the same image count.
        """
        if not hasattr(self, "_lengths"):
            self._lengths = self.list_data_dict.lengths
        return self._lengths

    @property
    def has_exact_visual_costs(self) -> bool:
        return bool(getattr(self.list_data_dict, "has_exact_visual_costs", False))

    @property
    def vggt_max_grid_heights(self):
        if not self.has_exact_visual_costs:
            raise AttributeError("VQA dataset has no exact visual costs")
        return self.list_data_dict.vggt_max_grid_heights

    @property
    def vggt_grid_height_sums(self):
        if not self.has_exact_visual_costs:
            raise AttributeError("VQA dataset has no exact visual costs")
        return self.list_data_dict.vggt_grid_height_sums

    @property
    def modality_lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            cur_len = sum(
                len(conv["value"].split()) for conv in sample["conversations"]
            )
            cur_len = (
                cur_len if ("image" in sample) or ("video" in sample) else -cur_len
            )
            length_list.append(cur_len)
        return length_list

    @property
    def pre_calculated_length(self):
        if "num_tokens" in self.list_data_dict[0]:
            length_list = [sample["num_tokens"] for sample in self.list_data_dict]
            return np.array(length_list)
        else:
            print("No pre-calculated length available.")
            return np.array([1] * len(self.list_data_dict))

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        if i >= len(self) or i < -len(self):
            raise IndexError(
                f"index {i} is out of range for a dataset of {len(self)} samples"
            )
        if i < 0:
            i += len(self)
        stats = getattr(self, "_sample_replacement_stats", None)
        if stats is None:
            stats = self._sample_replacement_stats = Counter()
        stats["requests"] += 1

        replacement_attempts = max(
            0, int(getattr(self, "sample_replacement_attempts", 0) or 0)
        )
        candidate_indices = [i]
        replacement_index = getattr(self.list_data_dict, "replacement_index", None)
        for attempt in range(1, replacement_attempts + 1):
            if replacement_index is not None:
                candidate_indices.append(int(replacement_index(i, attempt)))
            else:
                candidate_indices.append((i + attempt) % len(self))

        failures = []
        for replacement_attempt, candidate_index in enumerate(candidate_indices):
            same_row_retries = 3
            for retry in range(same_row_retries):
                try:
                    sources = self.list_data_dict[candidate_index]
                    if isinstance(sources, dict):
                        sources = [sources]
                    if self.strict_sample_contract:
                        self._validate_raw_source_contract(sources, candidate_index)
                    sample = self.item_fn(sources)
                    if replacement_attempt:
                        stats["replacements"] += 1
                        print(
                            "[sample-replacement] "
                            f"requested_index={i} replacement_index={candidate_index} "
                            f"attempt={replacement_attempt} "
                            f"replacement={self._sample_provenance(candidate_index)}",
                            flush=True,
                        )
                    return sample
                except Exception as exc:
                    if not self._is_replaceable_sample_error(exc):
                        raise
                    retryable = isinstance(exc, OSError) and not isinstance(
                        exc, FileNotFoundError
                    )
                    if retryable and retry + 1 < same_row_retries:
                        print(
                            f"[sample-io-retry] index={candidate_index} "
                            f"try={retry + 1}/{same_row_retries} "
                            f"error={type(exc).__name__}: {exc}",
                            flush=True,
                        )
                        time.sleep(0.1)
                        continue
                    failures.append((candidate_index, exc))
                    stats["candidate_failures"] += 1
                    print(
                        "[sample-invalid] "
                        f"requested_index={i} candidate_index={candidate_index} "
                        f"replacement_attempt={replacement_attempt} "
                        f"sample={self._sample_provenance(candidate_index)} "
                        f"error={type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    self._check_sample_replacement_abort_rate(stats, exc)
                    break

        details = "; ".join(
            f"index={index}:{type(exc).__name__}:{exc}"
            for index, exc in failures[-4:]
        )
        raise RuntimeError(
            f"JSON/VQA sample {self._sample_provenance(i)} exhausted "
            f"{replacement_attempts} deterministic same-source replacements: "
            f"{details}"
        ) from failures[-1][1]

    @staticmethod
    def _is_replaceable_sample_error(exc: Exception) -> bool:
        """Accept malformed/missing sample data, but never hide model-code bugs."""

        return isinstance(
            exc,
            (SampleContractError, ValueError, KeyError, TypeError, OSError),
        )

    def _sample_provenance(self, index: int) -> dict[str, Any]:
        try:
            source = self.list_data_dict[index]
            source = source[0] if isinstance(source, list) else source
            return {
                "index": int(index),
                "dataset": source.get("_spavla_dataset_name"),
                "source": source.get("_spavla_source"),
                "capability": source.get("_spavla_capability"),
                "id": source.get("id"),
            }
        except Exception as exc:
            return {
                "index": int(index),
                "provenance_error": f"{type(exc).__name__}: {exc}",
            }

    def _check_sample_replacement_abort_rate(
        self, stats: Counter, cause: Exception
    ) -> None:
        abort_after = max(
            0, int(getattr(self, "sample_replacement_abort_after", 0) or 0)
        )
        abort_rate = float(
            getattr(self, "sample_replacement_abort_rate", 0.0) or 0.0
        )
        requests = int(stats["requests"])
        if abort_after <= 0 or abort_rate <= 0.0 or requests < abort_after:
            return
        failures = int(stats["candidate_failures"])
        observed = failures / requests
        if observed > abort_rate:
            raise RuntimeError(
                "invalid JSON/VQA sample rate exceeded the safety threshold: "
                f"candidate_failures={failures}, requests={requests}, "
                f"rate={observed:.6f}, limit={abort_rate:.6f}"
            ) from cause

    def _validate_raw_source_contract(self, sources, index: int) -> None:
        image_count = sum(_json_record_image_count(source) for source in sources)
        placeholder_count = sum(
            _json_record_placeholder_count(source) for source in sources
        )
        if image_count != placeholder_count:
            raise SampleContractError(
                f"sample {index} has {image_count} images but "
                f"{placeholder_count} <image> placeholders"
            )
        max_images = int(getattr(self.data_args, "max_images", 0) or 0)
        if max_images > 0 and image_count > max_images:
            raise SampleContractError(
                f"sample {index} has {image_count} images, above max_images="
                f"{max_images}"
            )

    def _get_item(self, sources) -> Dict[str, torch.Tensor]:
        raw_source = sources[0] if isinstance(sources, list) else sources
        data_dict = preprocess_qwen_visual(
            sources,
            self.processor,
        )

        seq_len = data_dict["input_ids"][0].size(0)
        if self.strict_sample_contract and seq_len > self.tokenizer.model_max_length:
            raw_source = sources[0]
            raise SampleContractError(
                f"sample {raw_source.get('_spavla_dataset_name')}:{raw_source.get('id', '?')} "
                f"tokenizes to {seq_len} tokens, above model_max_length="
                f"{self.tokenizer.model_max_length}; refusing silent truncation"
            )

        if self.strict_sample_contract:
            raw_source = sources[0]
            expected_frames = sum(_json_record_image_count(source) for source in sources)
            frame_counts = data_dict.get("vggt_n_image_frames")
            vggt_images = data_dict.get("vggt_images")
            image_grids = data_dict.get("image_grid_thw")
            if frame_counts is None or vggt_images is None or image_grids is None:
                raise SampleContractError(
                    f"sample {raw_source.get('_spavla_dataset_name')}:"
                    f"{raw_source.get('id', '?')} lost its visual tensors"
                )
            materialized_frames = int(vggt_images.shape[0])
            if (
                int(frame_counts.sum()) != expected_frames
                or materialized_frames != expected_frames
                or int(image_grids.shape[0]) != expected_frames
            ):
                raise SampleContractError(
                    f"sample {raw_source.get('_spavla_dataset_name')}:"
                    f"{raw_source.get('id', '?')} declares {expected_frames} images "
                    f"but produced frame_counts={int(frame_counts.sum())}, "
                    f"vggt={materialized_frames}, qwen_grids={int(image_grids.shape[0])}"
                )

        if "image_grid_thw" in data_dict:
            grid_thw = data_dict.get("image_grid_thw")
            if not isinstance(grid_thw, Sequence):
                grid_thw = [grid_thw]
        else:
            grid_thw = None

        if "video_grid_thw" in data_dict:
            video_grid_thw = data_dict.get("video_grid_thw")
            if not isinstance(video_grid_thw, Sequence):
                video_grid_thw = [video_grid_thw]
            second_per_grid_ts = [
                self.processor.video_processor.temporal_patch_size
                / self.processor.video_processor.fps
            ] * len(video_grid_thw)
        else:
            video_grid_thw = None
            second_per_grid_ts = None

        position_ids, _ = self.get_rope_index(
            self.merge_size,
            data_dict["input_ids"],
            image_grid_thw=torch.cat(grid_thw, dim=0) if grid_thw else None,
            video_grid_thw=(
                torch.cat(video_grid_thw, dim=0) if video_grid_thw else None
            ),
            second_per_grid_ts=second_per_grid_ts if second_per_grid_ts else None,
        )

        data_dict["position_ids"] = position_ids
        data_dict["attention_mask"] = [seq_len]

        # ── Action expert data (Stage 3) ──
        if self.action_expert:
            data_dict = self._add_action_data(data_dict, raw_source)

        if self.strict_sample_contract:
            has_labels = bool((data_dict["labels"] != IGNORE_INDEX).any())
            requires_lm_labels = (
                not self.action_expert
                or not bool(data_dict["action_loss_mask"])
            )
            if requires_lm_labels and not has_labels:
                raise SampleContractError(
                    f"reasoning/VQA sample {raw_source.get('_spavla_dataset_name')}:"
                    f"{raw_source.get('id', '?')} produced no LM labels"
                )

        return data_dict

    def _add_action_data(self, data_dict: Dict, source: Dict) -> Dict:
        """Extract action/state data from source and add to data_dict with padding."""
        actions = source.get("actions")
        robot_state = source.get("robot_state")

        if actions is not None:
            actions = torch.tensor(actions, dtype=torch.float32)  # (T, D_act)
            if actions.ndim != 2:
                raise SampleContractError(
                    f"JSON action target must have shape (T, D), got {tuple(actions.shape)}"
                )
            T, D_act = actions.shape
            if self.strict_sample_contract and T != self.n_action_steps:
                raise SampleContractError(
                    f"JSON action target has T={T}, expected exactly "
                    f"n_action_steps={self.n_action_steps}"
                )
            if D_act > self.max_action_dim:
                raise SampleContractError(
                    f"JSON action target has D={D_act}, above max_action_dim="
                    f"{self.max_action_dim}"
                )
            # Truncate or pad time steps
            if T > self.n_action_steps:
                actions = actions[:self.n_action_steps]
            elif T < self.n_action_steps:
                pad = torch.zeros(self.n_action_steps - T, D_act, dtype=torch.float32)
                actions = torch.cat([actions, pad], dim=0)
            # Pad action dim
            if D_act < self.max_action_dim:
                actions = torch.nn.functional.pad(actions, (0, self.max_action_dim - D_act))
            # DOF mask: 1 for valid dims, 0 for padding
            dof_mask = torch.zeros(self.max_action_dim, dtype=torch.float32)
            dof_mask[:D_act] = 1.0
            data_dict["actions"] = actions           # (n_action_steps, max_action_dim)
            data_dict["dof_mask"] = dof_mask         # (max_action_dim,)
        else:
            data_dict["actions"] = torch.zeros(self.n_action_steps, self.max_action_dim, dtype=torch.float32)
            data_dict["dof_mask"] = torch.zeros(self.max_action_dim, dtype=torch.float32)

        if robot_state is not None:
            robot_state = torch.tensor(robot_state, dtype=torch.float32)  # (D_state,)
            if robot_state.ndim != 1:
                raise SampleContractError(
                    "JSON robot_state must be one-dimensional, got "
                    f"{tuple(robot_state.shape)}"
                )
            D_state = robot_state.shape[0]
            if D_state > self.max_state_dim:
                raise SampleContractError(
                    f"JSON robot_state has D={D_state}, above max_state_dim="
                    f"{self.max_state_dim}"
                )
            if D_state < self.max_state_dim:
                robot_state = torch.nn.functional.pad(robot_state, (0, self.max_state_dim - D_state))
            data_dict["robot_state"] = robot_state   # (max_state_dim,)
        else:
            data_dict["robot_state"] = torch.zeros(self.max_state_dim, dtype=torch.float32)

        has_real_actions = actions is not None
        data_dict["action_loss_mask"] = torch.tensor(
            float(has_real_actions), dtype=torch.float32
        )
        data_dict["dataset_id"] = torch.tensor(
            int(source.get("_spavla_dataset_id", 0)), dtype=torch.long
        )
        from qwenvl.data.lerobot.supervision import (
            LEGACY_JOINT,
            REASONING_ONLY,
            SUPERVISION_MODE_IDS,
        )
        supervision_mode = LEGACY_JOINT if has_real_actions else REASONING_ONLY
        data_dict["supervision_mode_id"] = torch.tensor(
            SUPERVISION_MODE_IDS[supervision_mode], dtype=torch.long
        )

        return data_dict

    def _get_packed_item(self, sources) -> Dict[str, torch.Tensor]:

        if isinstance(sources, dict):
            return self._get_item([sources])

        if isinstance(sources, list):
            data_list = []
            new_data_dict = {}
            for source in sources:
                if isinstance(source, dict):
                    source = [source]
                if not isinstance(source, (list, tuple)) or len(source) != 1:
                    count = len(source) if hasattr(source, "__len__") else "unknown"
                    raise ValueError(
                        f"Expected a single packed record, got {type(source).__name__} "
                        f"with length {count}."
                    )
                data_list.append(self._get_item(source))

            input_ids = torch.cat([d["input_ids"] for d in data_list], dim=1)
            labels = torch.cat([d["labels"] for d in data_list], dim=1)
            position_ids = torch.cat([d["position_ids"] for d in data_list], dim=2)
            attention_mask = [
                d["attention_mask"][0] for d in data_list if "attention_mask" in d
            ]
            new_data_dict = {
                "input_ids": input_ids,
                "labels": labels,
                "position_ids": position_ids,
                "attention_mask": attention_mask if attention_mask else None,
            }

            if any("pixel_values" in d for d in data_list):
                new_data_dict.update(
                    {
                        "pixel_values": torch.cat(
                            [
                                d["pixel_values"]
                                for d in data_list
                                if "pixel_values" in d
                            ],
                            dim=0,
                        ),
                        "image_grid_thw": torch.cat(
                            [
                                d["image_grid_thw"]
                                for d in data_list
                                if "image_grid_thw" in d
                            ],
                            dim=0,
                        ),
                    }
                )

            if any("pixel_values_videos" in d for d in data_list):
                new_data_dict.update(
                    {
                        "pixel_values_videos": torch.cat(
                            [
                                d["pixel_values_videos"]
                                for d in data_list
                                if "pixel_values_videos" in d
                            ],
                            dim=0,
                        ),
                        "video_grid_thw": torch.cat(
                            [
                                d["video_grid_thw"]
                                for d in data_list
                                if "video_grid_thw" in d
                            ],
                            dim=0,
                        ),
                    }
                )

            if any("vggt_images" in d for d in data_list):
                new_data_dict["vggt_images"] = torch.cat(
                    [d["vggt_images"] for d in data_list if "vggt_images" in d],
                    dim=0,
                )

            if any("vggt_grid_hw" in d for d in data_list):
                new_data_dict["vggt_grid_hw"] = torch.cat(
                    [d["vggt_grid_hw"] for d in data_list if "vggt_grid_hw" in d],
                    dim=0,
                )

            if any("vggt_n_image_frames" in d for d in data_list):
                new_data_dict["vggt_n_image_frames"] = torch.cat(
                    [d["vggt_n_image_frames"] for d in data_list if "vggt_n_image_frames" in d],
                    dim=0,
                )

            return new_data_dict


def pad_and_cat(tensor_list):
    max_length = max(tensor.shape[2] for tensor in tensor_list)

    padded_tensors = []
    for tensor in tensor_list:
        pad_length = max_length - tensor.shape[2]
        padded_tensor = torch.nn.functional.pad(tensor, (0, pad_length), "constant", 1)
        padded_tensors.append(padded_tensor)

    stacked_tensor = torch.cat(padded_tensors, dim=1)

    return stacked_tensor


def _require_batch_field(instances: Sequence[Dict], field_name: str) -> None:
    missing = [index for index, instance in enumerate(instances) if field_name not in instance]
    if missing:
        raise ValueError(
            f"mixed batch has {field_name!r} on only some samples; missing at "
            f"indices {missing}. Per-sample contracts must not depend on which "
            "dataset happens to be first in the batch."
        )


def _cpu_int_rows(tensor: Optional[torch.Tensor], width: int):
    """Materialize small collator metadata before tensors move to CUDA."""

    if tensor is None:
        return None
    values = tensor.detach().cpu().tolist()
    rows = tuple(tuple(int(value) for value in row) for row in values)
    if any(len(row) != int(width) for row in rows):
        raise ValueError(
            f"expected metadata rows of width {width}, got {rows[:3]}"
        )
    return rows


def _attach_spavla_cpu_metadata(
    batch: Dict[str, Any],
    *,
    lm_supervised_flags: Optional[Sequence[bool]] = None,
) -> None:
    """Keep host-side grid/count values beside the canonical tensors.

    HuggingFace recursively moves tensors to the accelerator but leaves nested
    Python integers untouched. The custom Qwen/VGGT runtime can therefore use
    this sidecar for control flow without synchronizing CUDA scalars. Tensor
    inputs remain authoritative for all tensor math and checkpoint behavior.
    """

    metadata = {"version": 1}
    for key, width in (
        ("image_grid_thw", 3),
        ("video_grid_thw", 3),
        ("vggt_grid_hw", 2),
    ):
        rows = _cpu_int_rows(batch.get(key), width)
        if rows is not None:
            metadata[key] = rows

    frame_counts = batch.get("vggt_n_image_frames")
    if frame_counts is not None:
        metadata["vggt_n_image_frames"] = tuple(
            int(value) for value in frame_counts.detach().cpu().tolist()
        )

    # These predicates only control diagnostic key selection in the action
    # wrapper.  Computing them while the collated tensors are still on CPU
    # avoids dozens of scalar CUDA synchronizations inside every forward.
    dof_mask = batch.get("dof_mask")
    if dof_mask is not None:
        effective_dof_mask = dof_mask.detach()
        action_loss_mask = batch.get("action_loss_mask")
        if action_loss_mask is not None:
            action_loss_mask = action_loss_mask.detach()
            if action_loss_mask.ndim == 2 and action_loss_mask.shape[1] == 1:
                action_loss_mask = action_loss_mask[:, 0]
            if (
                action_loss_mask.ndim != 1
                or action_loss_mask.shape[0] != effective_dof_mask.shape[0]
            ):
                raise ValueError(
                    "action_loss_mask must have shape (B,) matching dof_mask; "
                    f"got {tuple(action_loss_mask.shape)} vs "
                    f"{tuple(effective_dof_mask.shape)}"
                )
            if not torch.isfinite(action_loss_mask).all():
                raise ValueError("action_loss_mask contains non-finite values")
            if not ((action_loss_mask == 0) | (action_loss_mask == 1)).all():
                raise ValueError(
                    "action_loss_mask values must be exactly 0 or 1"
                )
            effective_dof_mask = effective_dof_mask * action_loss_mask.to(
                dtype=effective_dof_mask.dtype
            ).unsqueeze(-1)
            metadata["action_loss_mask_validated"] = True

        valid_action_samples = effective_dof_mask.ne(0).any(dim=-1)
        valid_action_dims = effective_dof_mask.ne(0).any(dim=0)
        metadata["has_real_actions"] = bool(valid_action_samples.any())
        metadata["valid_action_sample_indices"] = tuple(
            index
            for index, is_valid in enumerate(valid_action_samples.tolist())
            if is_valid
        )
        metadata["valid_action_dims"] = tuple(
            index
            for index, is_valid in enumerate(valid_action_dims.tolist())
            if is_valid
        )

        dataset_id = batch.get("dataset_id")
        if dataset_id is not None:
            dataset_values = dataset_id.detach().cpu().tolist()
            action_flags = valid_action_samples.cpu().tolist()
            metadata["action_dataset_ids"] = tuple(
                sorted(
                    {
                        int(value)
                        for value, is_valid in zip(dataset_values, action_flags)
                        if is_valid
                    }
                )
            )

        supervision_mode_id = batch.get("supervision_mode_id")
        if supervision_mode_id is not None:
            mode_values = supervision_mode_id.detach().cpu().tolist()
            action_flags = valid_action_samples.cpu().tolist()
            metadata["action_supervision_mode_ids"] = tuple(
                sorted(
                    {
                        int(value)
                        for value, is_valid in zip(mode_values, action_flags)
                        if is_valid
                    }
                )
            )

    if lm_supervised_flags is None:
        labels = batch.get("labels")
        if labels is not None:
            if labels.ndim < 2:
                raise ValueError(
                    "labels must retain a batch dimension when deriving CPU metadata"
                )
            lm_supervised_flags = tuple(
                bool(value)
                for value in labels.detach().ne(-100).any(dim=-1).cpu().tolist()
            )

    if lm_supervised_flags is not None:
        lm_supervised_flags = tuple(bool(value) for value in lm_supervised_flags)
        dataset_id = batch.get("dataset_id")
        if dataset_id is not None:
            dataset_values = dataset_id.detach().cpu().tolist()
            if len(dataset_values) != len(lm_supervised_flags):
                raise ValueError(
                    "LM supervision flags must match dataset_id batch size; "
                    f"got {len(lm_supervised_flags)} vs {len(dataset_values)}"
                )
            metadata["lm_dataset_ids"] = tuple(
                sorted(
                    {
                        int(value)
                        for value, is_valid in zip(
                            dataset_values, lm_supervised_flags
                        )
                        if is_valid
                    }
                )
            )
        supervision_mode_id = batch.get("supervision_mode_id")
        if supervision_mode_id is not None:
            mode_values = supervision_mode_id.detach().cpu().tolist()
            if len(mode_values) != len(lm_supervised_flags):
                raise ValueError(
                    "LM supervision flags must match supervision_mode_id batch "
                    f"size; got {len(lm_supervised_flags)} vs {len(mode_values)}"
                )
            metadata["lm_supervision_mode_ids"] = tuple(
                sorted(
                    {
                        int(value)
                        for value, is_valid in zip(
                            mode_values, lm_supervised_flags
                        )
                        if is_valid
                    }
                )
            )

    batch["spavla_cpu_metadata"] = metadata if len(metadata) > 1 else None


@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, position_ids = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels", "position_ids")
        )
        input_ids = [ids.squeeze(0) for ids in input_ids]
        labels = [ids.squeeze(0) for ids in labels]
        unpadded_input_ids = input_ids
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        position_ids = pad_and_cat(position_ids)
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]
        position_ids = position_ids[:, :, : self.tokenizer.model_max_length]
        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )
        if any("action_context_mask" in instance for instance in instances):
            action_context_masks = []
            for instance, ids in zip(instances, unpadded_input_ids):
                raw_mask = instance.get("action_context_mask")
                if raw_mask is None:
                    action_context_masks.append(torch.ones_like(ids, dtype=torch.bool))
                else:
                    raw_mask = raw_mask.squeeze(0).to(dtype=torch.bool)
                    if raw_mask.shape != ids.shape:
                        raise ValueError(
                            "action_context_mask must match unpadded input_ids; "
                            f"got {tuple(raw_mask.shape)} vs {tuple(ids.shape)}"
                        )
                    action_context_masks.append(raw_mask)
            batch["action_context_mask"] = torch.nn.utils.rnn.pad_sequence(
                action_context_masks,
                batch_first=True,
                padding_value=False,
            )[:, : self.tokenizer.model_max_length]
            if torch.any(batch["action_context_mask"] & ~batch["attention_mask"]):
                raise ValueError("action_context_mask enables padded VLM tokens")
        images = list(
            instance["pixel_values"]
            for instance in instances
            if "pixel_values" in instance
        )
        videos = list(
            instance["pixel_values_videos"]
            for instance in instances
            if "pixel_values_videos" in instance
        )
        if len(images) != 0:
            concat_images = torch.cat([image for image in images], dim=0)
            grid_thw = [
                instance["image_grid_thw"]
                for instance in instances
                if "image_grid_thw" in instance
            ]
            grid_thw = torch.cat(grid_thw, dim=0)
        else:
            concat_images = None
            grid_thw = None

        if len(videos) != 0:
            concat_videos = torch.cat([video for video in videos], dim=0)
            video_grid_thw = [
                instance["video_grid_thw"]
                for instance in instances
                if "video_grid_thw" in instance
            ]
            video_grid_thw = torch.cat(video_grid_thw, dim=0)
        else:
            concat_videos = None
            video_grid_thw = None

        batch["pixel_values"] = concat_images
        batch["image_grid_thw"] = grid_thw
        batch["pixel_values_videos"] = concat_videos
        batch["video_grid_thw"] = video_grid_thw
        batch["position_ids"] = position_ids

        vggt_images = [
            instance["vggt_images"]
            for instance in instances
            if "vggt_images" in instance
        ]
        if len(vggt_images) != 0:
            # Preserve the legacy batch-wide rectangle. Aligned VGGT width is 504.
            max_h = max(v.shape[2] for v in vggt_images)
            padded = []
            for v in vggt_images:
                pad_h = max_h - v.shape[2]
                if pad_h > 0:
                    v = torch.nn.functional.pad(v, (0, 0, 0, pad_h), value=0.0)
                padded.append(v)
            batch["vggt_images"] = torch.cat(padded, dim=0)
        else:
            batch["vggt_images"] = None

        vggt_grid_hw = [
            instance["vggt_grid_hw"]
            for instance in instances
            if "vggt_grid_hw" in instance
        ]
        if len(vggt_grid_hw) != 0:
            batch["vggt_grid_hw"] = torch.cat(vggt_grid_hw, dim=0)
        else:
            batch["vggt_grid_hw"] = None

        vggt_n_image_frames = [
            instance["vggt_n_image_frames"]
            for instance in instances
            if "vggt_n_image_frames" in instance
        ]
        if len(vggt_n_image_frames) != 0:
            batch["vggt_n_image_frames"] = torch.cat(vggt_n_image_frames, dim=0)
        else:
            batch["vggt_n_image_frames"] = None

        # ── Action expert data ──
        if any("actions" in instance for instance in instances):
            _require_batch_field(instances, "actions")
            _require_batch_field(instances, "robot_state")
            _require_batch_field(instances, "dof_mask")
            batch["actions"] = torch.stack([inst["actions"] for inst in instances])
            batch["robot_state"] = torch.stack([inst["robot_state"] for inst in instances])
            batch["dof_mask"] = torch.stack([inst["dof_mask"] for inst in instances])
            if any("action_loss_mask" in inst for inst in instances):
                _require_batch_field(instances, "action_loss_mask")
                batch["action_loss_mask"] = torch.stack(
                    [inst["action_loss_mask"] for inst in instances]
                )
            if any("dataset_id" in inst for inst in instances):
                _require_batch_field(instances, "dataset_id")
                batch["dataset_id"] = torch.stack([inst["dataset_id"] for inst in instances])
            if any("supervision_mode_id" in inst for inst in instances):
                _require_batch_field(instances, "supervision_mode_id")
                batch["supervision_mode_id"] = torch.stack(
                    [inst["supervision_mode_id"] for inst in instances]
                )

        _attach_spavla_cpu_metadata(batch)
        return batch


@dataclass
class FlattenedDataCollatorForSupervisedDataset(DataCollatorForSupervisedDataset):
    """Collate examples into packed sequence with multi-modal support."""

    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        if any("action_context_mask" in instance for instance in instances):
            raise ValueError(
                "Action/VQA co-training must use data_flatten=false and "
                "data_packing=false; packed attention cannot preserve the "
                "per-sample inverse-dynamics action cutoff"
            )
        input_ids, labels, position_ids, attention_mask = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels", "position_ids", "attention_mask")
        )
        attention_mask = list(
            itertools.chain(
                *(
                    instance["attention_mask"]
                    for instance in instances
                    if "attention_mask" in instance
                )
            )
        )
        seq_lens = torch.tensor([0] + attention_mask, dtype=torch.int32)
        cumsum_seq_lens = torch.cumsum(seq_lens, dim=0, dtype=torch.int32)
        input_ids = torch.cat(input_ids, dim=1)
        labels = torch.cat(labels, dim=1)
        position_ids = torch.cat(position_ids, dim=2)

        batch = dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=cumsum_seq_lens,
            position_ids=position_ids,
        )
        images = list(
            instance["pixel_values"]
            for instance in instances
            if "pixel_values" in instance
        )
        videos = list(
            instance["pixel_values_videos"]
            for instance in instances
            if "pixel_values_videos" in instance
        )
        if len(images) != 0:
            concat_images = torch.cat([image for image in images], dim=0)
            grid_thw = [
                instance["image_grid_thw"]
                for instance in instances
                if "image_grid_thw" in instance
            ]
            grid_thw = torch.cat(grid_thw, dim=0)
        else:
            concat_images = None
            grid_thw = None

        if len(videos) != 0:
            concat_videos = torch.cat([video for video in videos], dim=0)
            video_grid_thw = [
                instance["video_grid_thw"]
                for instance in instances
                if "video_grid_thw" in instance
            ]
            video_grid_thw = torch.cat(video_grid_thw, dim=0)
        else:
            concat_videos = None
            video_grid_thw = None

        batch["pixel_values"] = concat_images
        batch["image_grid_thw"] = grid_thw
        batch["pixel_values_videos"] = concat_videos
        batch["video_grid_thw"] = video_grid_thw

        vggt_images = [
            instance["vggt_images"]
            for instance in instances
            if "vggt_images" in instance
        ]
        if len(vggt_images) != 0:
            # Preserve the legacy batch-wide rectangle. Aligned VGGT width is 504.
            max_h = max(v.shape[2] for v in vggt_images)
            padded = []
            for v in vggt_images:
                pad_h = max_h - v.shape[2]
                if pad_h > 0:
                    v = torch.nn.functional.pad(v, (0, 0, 0, pad_h), value=0.0)
                padded.append(v)
            batch["vggt_images"] = torch.cat(padded, dim=0)
        else:
            batch["vggt_images"] = None

        vggt_grid_hw = [
            instance["vggt_grid_hw"]
            for instance in instances
            if "vggt_grid_hw" in instance
        ]
        if len(vggt_grid_hw) != 0:
            batch["vggt_grid_hw"] = torch.cat(vggt_grid_hw, dim=0)
        else:
            batch["vggt_grid_hw"] = None

        vggt_n_image_frames = [
            instance["vggt_n_image_frames"]
            for instance in instances
            if "vggt_n_image_frames" in instance
        ]
        if len(vggt_n_image_frames) != 0:
            batch["vggt_n_image_frames"] = torch.cat(vggt_n_image_frames, dim=0)
        else:
            batch["vggt_n_image_frames"] = None

        # ── Action expert data ──
        if any("actions" in instance for instance in instances):
            _require_batch_field(instances, "actions")
            _require_batch_field(instances, "robot_state")
            _require_batch_field(instances, "dof_mask")
            batch["actions"] = torch.stack([inst["actions"] for inst in instances])
            batch["robot_state"] = torch.stack([inst["robot_state"] for inst in instances])
            batch["dof_mask"] = torch.stack([inst["dof_mask"] for inst in instances])
            if any("action_loss_mask" in inst for inst in instances):
                _require_batch_field(instances, "action_loss_mask")
                batch["action_loss_mask"] = torch.stack(
                    [inst["action_loss_mask"] for inst in instances]
                )
            if any("dataset_id" in inst for inst in instances):
                _require_batch_field(instances, "dataset_id")
                batch["dataset_id"] = torch.stack([inst["dataset_id"] for inst in instances])
            if any("supervision_mode_id" in inst for inst in instances):
                _require_batch_field(instances, "supervision_mode_id")
                batch["supervision_mode_id"] = torch.stack(
                    [inst["supervision_mode_id"] for inst in instances]
                )

        _attach_spavla_cpu_metadata(
            batch,
            lm_supervised_flags=tuple(
                bool(instance["labels"].detach().ne(-100).any())
                for instance in instances
            ),
        )
        return batch


class CostAwareConcatDataset(ConcatDataset):
    """ConcatDataset that carries per-sample cost through the concatenation.

    SpaVLABalancedSampler packs ranks by image count, and it looks the counts up
    with getattr(dataset, "image_counts", None).  A plain ConcatDataset has no
    such attribute, so concatenating robot data with the multi-image VQA sets
    would silently drop the balancing back to a plain length-grouped sampler --
    exactly when a mix of 1-, 2-, 4- and 8-image rows makes it matter most.
    Failing loudly here is the point: a sub-dataset that cannot report its cost
    is a bug to fix, not a case to paper over with a default.
    """

    def __init__(self, datasets):
        super().__init__(datasets)
        self._cost_metadata_cache = {}
        self._dataset_id_offsets = []
        self.dataset_names = []
        for index, dataset in enumerate(self.datasets):
            self._dataset_id_offsets.append(len(self.dataset_names))
            names = list(getattr(dataset, "dataset_names", []) or [])
            if not names:
                names = [f"{type(dataset).__name__}_{index}"]
            self.dataset_names.extend(names)
        self.mixture_sampling_groups = self._flatten_mixture_groups()

    def _flatten_mixture_groups(self) -> list[dict] | None:
        """Expose one exact sampler contract across nested VQA/robot data.

        A final indexed VQA stream already has its desired exposure count as
        ``len(dataset)``. A nested robot adapter may instead point at a larger
        annotation pool and declare smaller per-source target exposures. Mixing
        the two without flattening would silently sample by raw file length.
        """

        has_nested = any(
            getattr(dataset, "mixture_sampling_groups", None)
            for dataset in self.datasets
        )
        if not has_nested:
            return None

        flattened = []
        range_offset = 0
        name_offset = 0
        for child_index, dataset in enumerate(self.datasets):
            child_groups = list(
                getattr(dataset, "mixture_sampling_groups", None) or []
            )
            child_names = list(getattr(dataset, "dataset_names", []) or [])
            if not child_names:
                child_names = [f"{type(dataset).__name__}_{child_index}"]
            if not child_groups:
                flattened.append(
                    {
                        "dataset_id": name_offset,
                        "name": (
                            child_names[0]
                            if len(child_names) == 1
                            else "+".join(child_names)
                        ),
                        "start": range_offset,
                        "stop": range_offset + len(dataset),
                        "weight": float(len(dataset)),
                        "target_exposures": int(len(dataset)),
                    }
                )
            else:
                if not all("target_exposures" in group for group in child_groups):
                    raise ValueError(
                        "co-training a weighted child dataset with another data "
                        "source requires exact target_exposures on every child "
                        "group; raw annotation lengths are not the training mix"
                    )
                for group in child_groups:
                    target = int(group["target_exposures"])
                    flattened.append(
                        {
                            **dict(group),
                            "dataset_id": name_offset + int(group["dataset_id"]),
                            "start": range_offset + int(group["start"]),
                            "stop": range_offset + int(group["stop"]),
                            # At the outer level the declared counts are the
                            # authoritative 80:10:10 weights.
                            "weight": float(target),
                            "target_exposures": target,
                        }
                    )
            range_offset += len(dataset)
            name_offset += len(child_names)
        return flattened

    def __getitem__(self, index):
        if index >= len(self) or index < -len(self):
            raise IndexError(
                f"index {index} is out of range for a dataset of {len(self)} samples"
            )
        if index < 0:
            index = len(self) + index
        dataset_index = bisect.bisect_right(self.cumulative_sizes, index)
        sample_index = (
            index if dataset_index == 0
            else index - self.cumulative_sizes[dataset_index - 1]
        )
        sample = self.datasets[dataset_index][sample_index]
        if isinstance(sample, dict) and "dataset_id" in sample:
            sample = dict(sample)
            local_id = sample["dataset_id"]
            local_id_value = int(local_id.item()) if torch.is_tensor(local_id) else int(local_id)
            child_name_count = (
                self._dataset_id_offsets[dataset_index + 1]
                - self._dataset_id_offsets[dataset_index]
                if dataset_index + 1 < len(self._dataset_id_offsets)
                else len(self.dataset_names) - self._dataset_id_offsets[dataset_index]
            )
            if local_id_value < 0 or local_id_value >= child_name_count:
                raise ValueError(
                    f"sub-dataset {dataset_index} emitted dataset_id={local_id_value} "
                    f"for only {child_name_count} declared dataset name(s)"
                )
            sample["dataset_id"] = local_id + self._dataset_id_offsets[dataset_index]
        return sample

    def _gather(self, attribute: str, *, dtype) -> np.ndarray:
        cached = self._cost_metadata_cache.get(attribute)
        if cached is not None:
            return cached
        values = []
        for index, dataset in enumerate(self.datasets):
            part = getattr(dataset, attribute, None)
            if part is None:
                raise AttributeError(
                    f"sub-dataset {index} ({type(dataset).__name__}) does not "
                    f"expose '{attribute}', so per-rank cost cannot be computed "
                    "for the concatenated dataset and batch balancing would be "
                    "silently disabled"
                )
            array = np.asarray(part, dtype=dtype)
            if array.ndim != 1 or len(array) != len(dataset):
                raise ValueError(
                    f"sub-dataset {index} ({type(dataset).__name__}) reports "
                    f"{len(array)} {attribute} for {len(dataset)} samples"
                )
            values.append(array)
        result = (
            np.concatenate(values)
            if values
            else np.empty(0, dtype=dtype)
        )
        self._cost_metadata_cache[attribute] = result
        return result

    @property
    def image_counts(self):
        return self._gather("image_counts", dtype=np.uint8)

    @property
    def lengths(self):
        return self._gather("lengths", dtype=np.int32)

    @property
    def action_counts(self):
        return self._gather("action_counts", dtype=np.uint8)

    @property
    def has_exact_visual_costs(self) -> bool:
        return bool(self.datasets) and all(
            bool(getattr(dataset, "has_exact_visual_costs", False))
            for dataset in self.datasets
        )

    @property
    def vggt_max_grid_heights(self):
        if not self.has_exact_visual_costs:
            raise AttributeError(
                "not every concatenated dataset exposes exact VGGT heights"
            )
        return self._gather("vggt_max_grid_heights", dtype=np.uint16)

    @property
    def vggt_grid_height_sums(self):
        if not self.has_exact_visual_costs:
            raise AttributeError(
                "not every concatenated dataset exposes exact VGGT height sums"
            )
        return self._gather("vggt_grid_height_sums", dtype=np.uint16)


def _collect_episode_ids(dataset) -> set[int]:
    episode_ids: set[int] = set()
    visited: set[int] = set()

    def visit(value):
        if value is None or id(value) in visited:
            return
        visited.add(id(value))
        values = getattr(value, "_episode_ids", None)
        if values is not None:
            episode_ids.update(int(item) for item in values)
        for child in getattr(value, "datasets", []) or []:
            visit(child)
        child = getattr(value, "dataset", None)
        if child is not value:
            visit(child)

    visit(dataset)
    return episode_ids


def validate_episode_disjointness(train_dataset, eval_dataset) -> dict:
    train_episodes = _collect_episode_ids(train_dataset)
    eval_episodes = _collect_episode_ids(eval_dataset)
    overlap = train_episodes & eval_episodes
    if overlap:
        preview = sorted(overlap)[:20]
        raise ValueError(
            f"train/eval annotations share {len(overlap)} episode_ids "
            f"(first: {preview}); stride-1 Bridge rows would leak"
        )
    if not train_episodes or not eval_episodes:
        raise ValueError(
            "held-out eval was requested but train/eval episode IDs could not "
            "both be recovered from the annotation-backed datasets"
        )
    return {
        "key": "episode_id",
        "train_episodes": len(train_episodes),
        "eval_episodes": len(eval_episodes),
        "overlap": 0,
    }


def make_supervised_data_module(processor, data_args,
                                action_expert=False, max_action_dim=32,
                                max_state_dim=32, n_action_steps=16) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    datasets = []

    # JSON/JSONL datasets (existing pipeline)
    if data_args.dataset_use:
        json_dataset = LazySupervisedDataset(processor, data_args=data_args,
                                              action_expert=action_expert,
                                              max_action_dim=max_action_dim,
                                              max_state_dim=max_state_dim,
                                              n_action_steps=n_action_steps)
        datasets.append(json_dataset)

    # LeRobot datasets (new pipeline)
    lerobot_config = getattr(data_args, 'lerobot_data_config', None)
    if lerobot_config:
        from qwenvl.data.lerobot import make_lerobot_dataset
        lerobot_ds = make_lerobot_dataset(
            data_cfg=lerobot_config,
            processor=processor,
            data_args=data_args,
            action_expert=action_expert,
            max_action_dim=max_action_dim,
            max_state_dim=max_state_dim,
            n_action_steps=n_action_steps,
        )
        datasets.append(lerobot_ds)
        rank0_print(f"LeRobot dataset: {len(lerobot_ds)} samples")

    if len(datasets) == 0:
        raise ValueError("No datasets configured. Set --dataset_use or --lerobot_data_config.")
    elif len(datasets) == 1:
        train_dataset = datasets[0]
    else:
        train_dataset = CostAwareConcatDataset(datasets)
        rank0_print(f"Combined dataset: {len(train_dataset)} samples "
                     f"({' + '.join(str(len(d)) for d in datasets)})")

    # Held-out eval set.  Built through the same factory so it is tokenized,
    # routed and normalized identically to training -- a divergence here would
    # show up as a loss offset and be mistaken for a generalization gap.
    eval_dataset = None
    eval_config = getattr(data_args, "lerobot_eval_data_config", None)
    if eval_config:
        from qwenvl.data.lerobot import make_lerobot_dataset
        eval_dataset = make_lerobot_dataset(
            data_cfg=eval_config,
            processor=processor,
            data_args=data_args,
            action_expert=action_expert,
            max_action_dim=max_action_dim,
            max_state_dim=max_state_dim,
            n_action_steps=n_action_steps,
        )
        rank0_print(f"LeRobot held-out eval dataset: {len(eval_dataset)} samples")
        disjointness = validate_episode_disjointness(train_dataset, eval_dataset)
        train_dataset.heldout_disjointness = disjointness
        eval_dataset.heldout_disjointness = disjointness
        rank0_print(
            "LeRobot held-out episode disjointness: "
            f"{disjointness['train_episodes']} train / "
            f"{disjointness['eval_episodes']} eval / 0 overlap"
        )

    if data_args.data_flatten or data_args.data_packing:
        data_collator = FlattenedDataCollatorForSupervisedDataset(processor.tokenizer)
    else:
        data_collator = DataCollatorForSupervisedDataset(processor.tokenizer)

    return dict(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )


if __name__ == "__main__":
    pass
