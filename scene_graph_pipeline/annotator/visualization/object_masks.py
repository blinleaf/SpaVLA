#!/usr/bin/env python3
"""Real-time object-mask video.

For each episode, segment objects on a representative frame, detect their
masks on every frame with the deployed Grounded-SAM2 service, then render a video where
every object is overlaid with its own translucent colored mask and its OBB
metric dimensions (LxWxH in cm) annotated as small text at the object center.

This is a *mask-centric* view (complements ``scene-reproj`` which draws 3D
OBB wireframes). Object metrics are estimated once on a representative frame
(the calibration is per-episode), so the LxWxH text is constant across frames
while the colored mask follows each object frame-by-frame.

Usage (bypass LLM with --objects when the LLM quota is unavailable):
    python -m annotator.visualization object-masks --episode 5 \
        --objects "cup,bowl,plate,bottle,tabletop"
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ANNOTATOR_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ANNOTATOR_ROOT))
sys.path.insert(0, str(ANNOTATOR_ROOT.parent))

from annotator.datasets.lerobot.loader import LeRobotLoader
from annotator.utils.depth_client import DepthClient
from annotator.utils.grounded_sam2_client import GroundedSAM2Client
from annotator.utils.cotracker_client import CoTrackerClient
from annotator.utils.state_extractor import extract_bridge_eef_data, get_gripper_states
from annotator.pipeline.scene_graph.episode_scene import estimate_aligned_scene
from annotator.configs.pipeline_config import get_default_config
from annotator.visualization.episode_objects import (
    build_grounding_prompt,
    resolve_episode_objects,
    segment_objects_across_frames,
    segment_seed_objects,
)
from annotator.visualization.output_run import (
    add_output_arguments,
    execute_episode_batch,
)
from annotator.utils.logger import setup_logger
from annotator.utils.visualization import (
    DEFAULT_PALETTE_RGB,
    RGBVideoWriter,
    append_side_panel,
    draw_badge,
    draw_text,
    make_info_panel,
    mask_centroid,
    normalize_mask,
    overlay_mask,
    save_rgb_image,
)

DATA_DIR = "data/bridge_orig_1.0.0_lerobot"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, default=5)
    parser.add_argument("--episode-end", type=int, default=None,
                        help="Run episodes from --episode to --episode-end (inclusive)")
    parser.add_argument("--camera", type=str, default="image_0")
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument(
        "--grounded-sam2-socket",
        type=str,
        default="/tmp/gsam2_hf.sock",
        help="Grounded-SAM2 Unix socket used by this visualization worker",
    )
    parser.add_argument("--objects", type=str, default=None,
                        help="Comma-separated object names; overrides --object-list and the LLM")
    parser.add_argument("--object-list", type=str,
                        default="data/bridge_anno_all_object_list_only/"
                                "object_list_53192ep_20260402_133649/object_list.json",
                        help="Precomputed per-episode object list JSON (keyed by episode_NNNNNN). "
                             "Used when --objects is not given; bypasses the LLM. Set '' to force LLM.")
    add_output_arguments(parser)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.45,
                        help="Mask overlay opacity (0=transparent, 1=opaque)")
    parser.add_argument("--upscale", type=int, default=3)
    args = parser.parse_args(argv)

    episodes = ([args.episode] if args.episode_end is None
                else list(range(args.episode, args.episode_end + 1)))
    return execute_episode_batch("object_masks", args, episodes, run_episode)


def run_episode(episode, args):
    logger = setup_logger(
        __file__, log_file=Path(args.output_dir) / "run.log", force_new=True,
    )
    logger.info(f"\n{'='*60}\nEpisode {episode} (object-mask video)\n{'='*60}")
    camera = args.camera

    loader = LeRobotLoader(DATA_DIR, image_key=f"observation.images.{camera}", verbose=False)
    loader.load()
    images, states = [], []
    for step in loader.iter_episode(episode):
        images.append(step['image'])
        states.append(step['state'])
        if len(images) >= args.max_frames:
            break
    states = np.array(states)
    images_np = [np.array(img) for img in images]
    n_frames = len(images_np)
    H, W = images_np[0].shape[:2]
    eef_positions, eef_quaternions = extract_bridge_eef_data(states)
    gripper_states = get_gripper_states(states, 'bridge')

    seed_idx = n_frames // 2  # 中间帧通常物体可见性最好,用作分割与度量参考帧
    seed_image = images[seed_idx]

    gsam2_client = GroundedSAM2Client(
        socket_path=getattr(
            args, "grounded_sam2_socket", "/tmp/gsam2_hf.sock"
        )
    )
    cotracker_client = CoTrackerClient(url="http://localhost:5051")
    depth_client = DepthClient(host="localhost", port=5050)
    config = get_default_config("bridge")

    selection = resolve_episode_objects(
        episode, seed_image, args.objects, args.object_list,
    )
    identified_objects = list(selection.labels)
    support_surface_name = selection.support_surface_name
    grounding_prompt = build_grounding_prompt(identified_objects)
    logger.info(
        "Objects [%s]: %s | support=%r",
        selection.source, identified_objects, support_surface_name,
    )

    seed_objects = segment_seed_objects(
        gsam2_client, seed_image, grounding_prompt,
        object_labels=identified_objects,
    )
    if not seed_objects:
        logger.warning("No objects segmented; skipping episode")
        return
    ordered_labels = list(seed_objects.keys())
    color_of = {
        lab: DEFAULT_PALETTE_RGB[i % len(DEFAULT_PALETTE_RGB)]
        for i, lab in enumerate(ordered_labels)
    }
    obj_id_to_label = {i: lab for i, lab in enumerate(ordered_labels)}

    per_frame_masks = segment_objects_across_frames(
        logger, gsam2_client, images, seed_idx, seed_objects,
        grounding_prompt,
    )

    # ---- 标定 + 度量 (一次性, 用于 LxWxH 文字) ----
    object_metrics = _estimate_metrics(
        logger, config, gsam2_client, cotracker_client, depth_client,
        camera, images, images_np, seed_image, seed_idx, seed_objects,
        eef_positions, eef_quaternions, gripper_states, H, W,
        support_surface_name=support_surface_name,
    )

    # ---- 渲染视频 ----
    up = args.upscale
    out_dir = Path(args.output_dir) / f"ep{episode:03d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / "object_masks.mp4"
    with RGBVideoWriter(video_path, fps=args.fps) as writer:
        for fi in range(n_frames):
            frame = cv2.resize(
                images_np[fi], (W * up, H * up),
                interpolation=cv2.INTER_NEAREST,
            )
            rows = []
            visible_count = 0
            for obj_id, lab in obj_id_to_label.items():
                masks_list = per_frame_masks.get(lab)
                frame_mask = (
                    masks_list[fi]
                    if masks_list and fi < len(masks_list)
                    else None
                )
                color = color_of[lab]
                metric = object_metrics.get(lab)
                details = []
                if metric is not None:
                    details.append(
                        f"{metric.length * 100:.0f} x {metric.width * 100:.0f} x "
                        f"{metric.height * 100:.0f} cm"
                    )
                else:
                    details.append("metric unavailable")

                if frame_mask is None:
                    details.append("mask missing")
                else:
                    mask = normalize_mask(frame_mask, (H, W))
                    centroid = mask_centroid(mask)
                    if centroid is None:
                        details.append("empty mask")
                    else:
                        visible_count += 1
                        mask_up = cv2.resize(
                            mask.astype(np.uint8), (W * up, H * up),
                            interpolation=cv2.INTER_NEAREST,
                        ).astype(bool)
                        frame = overlay_mask(
                            frame, mask_up, color, alpha=args.alpha,
                            contour_thickness=2,
                        )
                        draw_badge(
                            frame,
                            (centroid[0] * up, centroid[1] * up),
                            str(obj_id + 1),
                            color,
                        )
                        details.append(f"mask area {int(mask.sum())} px")
                rows.append((color, f"[{obj_id + 1}] {lab}", tuple(details)))

            seed_tag = "  SEED" if fi == seed_idx else ""
            draw_text(
                frame, f"frame {fi}{seed_tag}", (10, 22),
                (255, 255, 255), 0.52, 1,
            )
            panel = make_info_panel(
                frame.shape[0],
                f"Object masks / episode {episode}",
                header_lines=(
                    f"visible {visible_count}/{len(ordered_labels)}",
                    f"seed frame {seed_idx}  alpha {args.alpha:.2f}",
                ),
                rows=rows,
            )
            canvas = append_side_panel(frame, panel)
            writer.write(canvas)
            if fi == seed_idx:
                save_rgb_image(out_dir / "preview.png", canvas)

    logger.info(f"Saved object-mask video: {video_path}")


def _estimate_metrics(logger, config, gsam2_client, cotracker_client, depth_client,
                      camera, images, images_np, seed_image, seed_idx, seed_objects,
                      eef_positions, eef_quaternions, gripper_states, H, W,
                      support_surface_name=None):
    """Estimate seed-frame metrics through the shared aligned-scene path."""
    object_metrics, alignment, _, _ = estimate_aligned_scene(
        logger, config, gsam2_client, cotracker_client, depth_client,
        camera, images, images_np, seed_image, seed_idx, seed_objects,
        eef_positions, eef_quaternions, gripper_states, H, W,
        support_surface_name, compute_frame_depths=False,
    )
    if alignment is None:
        return {}
    for label, metrics in object_metrics.items():
        if metrics is None:
            continue
        basin_depth = getattr(metrics, "basin_depth", None)
        basin = f" basin={basin_depth * 100:.1f}cm" if basin_depth else ""
        logger.info(
            "  [%s] L=%.1f W=%.1f H=%.1fcm type=%s%s",
            label, metrics.length * 100, metrics.width * 100,
            metrics.height * 100, metrics.support_type, basin,
        )
    return object_metrics



if __name__ == "__main__":
    main()
