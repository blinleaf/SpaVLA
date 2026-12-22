#!/usr/bin/env python3
"""Visualize scene objects by reprojecting base-frame OBBs into the image.

Green = OBB wireframe, Red = EEF reprojection, labels with dimensions.
"""

import sys
import json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image

ANNOTATOR_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ANNOTATOR_ROOT))
sys.path.insert(0, str(ANNOTATOR_ROOT.parent))

from annotator.utils.depth_client import DepthClient
from annotator.utils.grounded_sam2_client import GroundedSAM2Client
from annotator.utils.cotracker_client import CoTrackerClient
from annotator.utils.state_extractor import extract_bridge_eef_data, get_gripper_states
from annotator.pipeline.metric_3d.depth_corrector import DepthCorrector, Alignment3DResult
from annotator.pipeline.metric_3d.metric_estimator import MetricEstimator
from annotator.pipeline.calibration.eef_tracker import EEFTracker
from annotator.pipeline.calibration.camera_calibrator import CameraCalibrator
from annotator.pipeline.metric_3d.focal_estimator import DATASET_FOCAL_TABLE
from annotator.pipeline.metric_3d.geometry import (
    build_obb_corners,
    mask_iou,
    project_base_to_pixel as _project_base_to_pixel,
    rasterize_projected_base_obb_mask,
)
from annotator.configs.pipeline_config import get_default_config
from annotator.utils.logger import setup_logger
from annotator.visualization.episode_objects import (
    build_grounding_prompt,
    resolve_episode_objects,
    segment_seed_objects,
)
from annotator.visualization.output_run import (
    add_output_arguments,
    execute_episode_batch,
)
from annotator.utils.visualization import (
    DEFAULT_PALETTE_RGB,
    RGBVideoWriter,
    append_side_panel,
    draw_badge,
    draw_text,
    draw_wireframe,
    save_rgb_image,
)


BOX_EDGES = [
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def project_base_to_pixel(pts_base, alignment, K):
    """Wrapper: project base-frame points using Alignment3DResult."""
    return _project_base_to_pixel(pts_base, alignment.R_cb, alignment.t_cb, alignment.scale, K)


def draw_obb_on_image(img, corners_2d, color, thickness=1):
    """Draw OBB wireframe on image."""
    return draw_wireframe(img, corners_2d, BOX_EDGES, color, thickness)


def save_calibration_diagnostics(calibration, config, output_dir):
    """Write the shared quality report and a compact per-frame error chart."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = calibration.quality_report.to_dict()
    with open(output_dir / "calibration_quality.json", "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    errors = np.asarray(calibration.reproj_error_per_frame, dtype=np.float64)
    holdout_mask = np.asarray(calibration.holdout_frame_mask, dtype=bool)
    canvas = np.full((420, 900, 3), 248, dtype=np.uint8)
    left, right, top, bottom = 65, 875, 62, 355
    cv2.rectangle(canvas, (left, top), (right, bottom), (90, 90, 90), 1)
    weak_limit = float(getattr(config, "quality_weak_reproj_95p_px", 40.0))
    finite = errors[np.isfinite(errors)]
    ymax = max(weak_limit, float(np.percentile(finite, 95)) * 1.2 if len(finite) else weak_limit)
    ymax = min(max(ymax, 10.0), 100.0)

    def xy(frame_idx, error):
        x = left + int(frame_idx / max(len(errors) - 1, 1) * (right - left))
        y = bottom - int(np.clip(error / ymax, 0.0, 1.0) * (bottom - top))
        return x, y

    for threshold, color, label in (
        (float(getattr(config, "quality_ok_reproj_median_px", 12.0)), (60, 170, 60), "ok median"),
        (float(getattr(config, "quality_weak_reproj_median_px", 20.0)), (220, 150, 30), "weak median"),
    ):
        _, y = xy(0, threshold)
        cv2.line(canvas, (left, y), (right, y), color, 1, cv2.LINE_AA)
        draw_text(canvas, f"{label} {threshold:g}px", (right - 130, y - 5), color, 0.38, 1)

    for frame_idx, error in enumerate(errors):
        if not np.isfinite(error):
            continue
        color = (230, 140, 30) if holdout_mask[frame_idx] else (50, 105, 220)
        radius = 5 if holdout_mask[frame_idx] else 4
        cv2.circle(canvas, xy(frame_idx, float(error)), radius, color, -1, cv2.LINE_AA)

    draw_text(
        canvas,
        f"Calibration {report['status'].upper()} | score source: {report['reprojection_source']}",
        (left, 30),
        (25, 25, 25),
        0.62,
        1,
    )
    draw_text(
        canvas,
        f"fit=blue  holdout=orange | {report['n_valid_frames']} valid frames, "
        f"{report['n_robust_inliers']} robust inliers",
        (left, 50),
        (70, 70, 70),
        0.42,
        1,
    )
    draw_text(canvas, "frame", (right - 35, bottom + 28), (50, 50, 50), 0.4, 1)
    draw_text(canvas, f"0", (left - 5, bottom + 20), (50, 50, 50), 0.36, 1)
    draw_text(canvas, f"{ymax:.0f}px", (10, top + 5), (50, 50, 50), 0.36, 1)
    save_rgb_image(output_dir / "calibration_reprojection.png", canvas)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, default=4)
    parser.add_argument("--episode-end", type=int, default=None,
                        help="Run episodes from --episode to --episode-end (inclusive)")
    parser.add_argument("--camera", type=str, default="image_0")
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--test-frame", type=int, default=None)
    add_output_arguments(parser)
    parser.add_argument("--video", action="store_true",
                        help="Render OBB on every frame and output mp4 video")
    parser.add_argument("--fps", type=float, default=5.0,
                        help="Output video frame rate")
    parser.add_argument("--objects", type=str, default=None,
                        help="Comma-separated object names, skip LLM (e.g. 'cup,bowl')")
    parser.add_argument("--object-list", type=str,
                        default="data/bridge_anno_all_object_list_only/"
                                "object_list_53192ep_20260402_133649/object_list.json",
                        help="Precomputed per-episode object list; set '' to force LLM")
    args = parser.parse_args(argv)

    if args.episode_end is not None:
        episodes = list(range(args.episode, args.episode_end + 1))
    else:
        episodes = [args.episode]

    def _run_episode(episode, batch_args):
        return run_episode(
            episode, batch_args.camera, batch_args.max_frames,
            batch_args.test_frame, output_base=batch_args.output_dir,
            video=batch_args.video, objects_override=batch_args.objects,
            fps=batch_args.fps, object_list_path=batch_args.object_list,
        )

    return execute_episode_batch(
        "scene_reprojection", args, episodes, _run_episode,
    )


def run_episode(episode, camera, max_frames, test_frame_override,
                output_base=None, video=False, objects_override=None, fps=5.0,
                object_list_path=None):
    base_dir = output_base or "outputs/visualization/scene_reprojection/manual"
    logger = setup_logger(
        __file__, log_file=Path(base_dir) / "run.log", force_new=True,
    )
    logger.info(f"\n{'='*60}")
    logger.info(f"Episode {episode}")
    logger.info(f"{'='*60}")

    # Load data
    from annotator.datasets.lerobot.loader import LeRobotLoader
    data_dir = "data/bridge_orig_1.0.0_lerobot"
    loader = LeRobotLoader(data_dir, image_key=f"observation.images.{camera}", verbose=False)
    loader.load()

    images, states = [], []
    for step in loader.iter_episode(episode):
        images.append(step['image'])
        states.append(step['state'])
        if len(images) >= max_frames:
            break
    states = np.array(states)
    eef_positions, eef_quaternions = extract_bridge_eef_data(states)
    gripper_states = get_gripper_states(states, 'bridge')

    test_frame_idx = test_frame_override if test_frame_override is not None else len(images) // 2
    test_image = images[test_frame_idx]

    # Services
    gsam2_client = GroundedSAM2Client(socket_path="/tmp/gsam2_hf.sock")
    cotracker_client = CoTrackerClient(url="http://localhost:5051")
    depth_client = DepthClient(host="localhost", port=5050)

    config = get_default_config("bridge")
    eef_prompt = config.calibration.eef_prompts_by_dataset.get("bridge", config.calibration.eef_prompt)
    config.calibration.eef_prompt = eef_prompt

    selection = resolve_episode_objects(
        episode, test_image, objects_override, object_list_path,
    )
    identified_objects = list(selection.labels)
    grounding_prompt = build_grounding_prompt(identified_objects)
    logger.info("Objects [%s]: %s", selection.source, identified_objects)

    detected_objects = segment_seed_objects(
        gsam2_client, test_image, grounding_prompt,
        object_labels=identified_objects, min_mask_area=0,
    )

    # ---- EEF tracking + calibration ----
    eef_tracker = EEFTracker(config.calibration, gsam2_client, cotracker_client, logger)
    images_np = [np.array(img) for img in images]
    track_result = eef_tracker.track_camera(
        camera, images_np, eef_positions=eef_positions, use_multi_point=True
    )

    H, W = test_image.size[1], test_image.size[0]
    bridge_info = DATASET_FOCAL_TABLE.get("bridge", {})
    K_fixed = None
    if bridge_info and W == 256 and H == 256:
        K_fixed = np.array([
            [bridge_info["fx_256"], 0, W / 2],
            [0, bridge_info["fy_256"], H / 2],
            [0, 0, 1],
        ], dtype=np.float64)
        logger.info(f"  Using fixed Bridge K: fx={K_fixed[0,0]:.1f}, fy={K_fixed[1,1]:.1f}")

    points_for_calib = track_result.anchor_points_2d if track_result.anchor_points_2d is not None else track_result.points_2d
    valid_for_calib = track_result.anchor_visibility if track_result.anchor_visibility is not None else track_result.visibility

    camera_calibrator = CameraCalibrator(config.calibration, logger)

    depth_corrector = DepthCorrector(depth_client, logger)
    depth_result = depth_corrector.correct_depth(
        test_image, K_fixed if K_fixed is not None else np.array([[150.0, 0.0, W / 2], [0.0, 150.0, H / 2], [0.0, 0.0, 1.0]]), camera, return_intermediates=True
    )
    depth_metric = depth_result.depth_metric if depth_result.depth_metric is not None else depth_result.depth_corrected

    table_mask = None
    try:
        table_seg = gsam2_client.detect_and_segment(
            image=test_image, text_prompt="table . tabletop .",
            box_threshold=0.2, text_threshold=0.15,
        )
        if table_seg.get('num_detections', 0) > 0:
            table_mask = table_seg['masks'][int(np.argmax(table_seg['detection_scores']))]
    except Exception as exc:
        logger.warning(f"  Table detection failed: {exc}")

    calib_result = camera_calibrator.calibrate(
        points_2d=points_for_calib,
        eef_positions=eef_positions,
        eef_quaternions=eef_quaternions,
        valid_mask=valid_for_calib,
        image_shape=(H, W),
        fixed_intrinsics=K_fixed,
        depth_map=depth_metric,
        table_mask=table_mask,
        gripper_masks=track_result.masks,
        gripper_states=gripper_states,
        anchor_names=track_result.anchor_names,
    )
    K = calib_result.intrinsics

    alignment = Alignment3DResult.from_calibration(calib_result)
    quality_report = calib_result.quality_report
    calib_quality = quality_report.status.value
    calib_invalid_reasons = quality_report.reasons
    if quality_report.approximate:
        logger.warning(
            "  CALIBRATION %s (3D is approximate): %s",
            calib_quality.upper(),
            calib_invalid_reasons,
        )

    # ---- Depth + Metric estimation ----
    eval_depth = depth_metric

    metric_estimator = MetricEstimator(logger)
    table_plane = None
    table_normal = None
    try:
        table_normal_result = metric_estimator.estimate_table_normal(
            eval_depth,
            K,
            object_masks=[d['mask'].astype(bool) for d in detected_objects.values()],
        )
        if table_normal_result is not None:
            table_normal, _table_d, _, _ = table_normal_result
    except Exception as table_exc:
        logger.warning(f"  Table normal failed: {table_exc}")

    object_metrics = {}
    for label, data in detected_objects.items():
        mask = data['mask']
        if mask.sum() < 100:
            continue
        metrics = metric_estimator.estimate_single_frame(
            mask=mask, depth=eval_depth, intrinsics=K,
            use_obb=True, enable_filtering=True,
            table_normal=table_normal,
            table_plane=table_plane,
            object_name=label,
            alignment_3d=alignment,
        )
        object_metrics[label] = metrics
        logger.info(f"  {label}: {metrics}")
        if metrics.obb_center is not None:
            logger.info(f"    OBB center: {metrics.obb_center}")
            logger.info(f"    OBB extents: {metrics.obb_extents}")

    # ---- Visualization ----
    output_dir = Path(base_dir) / f"ep{episode:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    save_calibration_diagnostics(calib_result, config.calibration, output_dir)

    colors = DEFAULT_PALETTE_RGB

    def render_frame(img_pil, frame_idx, up=3, panel_w=300):
        """Render OBB + EEF overlay on an upscaled canvas with a side legend panel.

        Strategy: upscale the image FIRST (so text is crisp, not interpolated),
        keep the image itself minimal (OBB + numbered badge per object), and put
        all per-object metrics into a clean legend panel on the right.
        """
        base = np.array(img_pil)
        img_vis = cv2.resize(base, (W * up, H * up), interpolation=cv2.INTER_NEAREST)

        legend_rows = []  # (color, text lines for the object)

        # 仅 invalid 档降级为灰色细线; ok/weak 档保留彩色框
        boxes_reliable = calib_quality != 'invalid'
        for idx, (label, metrics) in enumerate(object_metrics.items()):
            color = colors[idx % len(colors)] if boxes_reliable else (140, 140, 140)
            obb_thick = 2 if boxes_reliable else 1
            tag = f"{idx + 1}"
            center_2d = project_base_to_pixel(metrics.center.reshape(1, 3), alignment, K)[0] * up
            cu, cv_ = int(center_2d[0]), int(center_2d[1])

            mask_iou_value = None
            refine_str = "n/a"
            if metrics.obb_center is not None and metrics.obb_rotation is not None:
                corners_3d = build_obb_corners(metrics.obb_center, metrics.obb_extents, metrics.obb_rotation)
                corners_2d = project_base_to_pixel(corners_3d, alignment, K) * up
                draw_obb_on_image(img_vis, corners_2d, color, thickness=obb_thick)

                obb_mask = rasterize_projected_base_obb_mask(
                    metrics.obb_center, metrics.obb_extents, metrics.obb_rotation,
                    alignment.R_cb, alignment.t_cb, alignment.scale, K, (H, W),
                )
                mask_iou_value = mask_iou(obb_mask, detected_objects[label]['mask'].astype(bool))
                obb_mask_up = cv2.resize(obb_mask.astype(np.uint8), (W * up, H * up),
                                         interpolation=cv2.INTER_NEAREST).astype(bool)
                overlay = np.zeros_like(img_vis)
                overlay[obb_mask_up] = color
                fill_alpha = {'ok': 0.22, 'weak': 0.16, 'invalid': 0.08}[calib_quality]
                img_vis = cv2.addWeighted(img_vis, 1.0, overlay, fill_alpha, 0.0)

                if metrics.refinement_attempted:
                    pre = metrics.refinement_pre_mask_iou
                    post = metrics.refinement_post_mask_iou if metrics.refinement_post_mask_iou is not None else pre
                    if metrics.refinement_applied and pre is not None:
                        refine_str = f"OK {pre:.2f}->{post:.2f}"
                    elif pre is not None:
                        refine_str = f"x  {pre:.2f}"
                    else:
                        refine_str = "x"
                else:
                    refine_str = "off"

            # Numbered badge on the object center (small, crisp)
            draw_badge(img_vis, (cu, cv_), tag, color)

            L_cm, W_cm, H_cm = metrics.length * 100, metrics.width * 100, metrics.height * 100
            iou_txt = f"{mask_iou_value:.2f}" if mask_iou_value is not None else "n/a"
            legend_rows.append((color, [
                f"[{tag}] {label}",
                f"     {L_cm:.0f}x{W_cm:.0f}x{H_cm:.0f}cm  IoU {iou_txt}",
                f"     refine {refine_str}",
            ]))

        # ---- Tracking / EEF / TCP markers (on image) ----
        if track_result.anchor_points_2d is not None and track_result.anchor_visibility is not None:
            for anchor_idx in range(track_result.anchor_points_2d.shape[1]):
                if track_result.anchor_visibility[frame_idx, anchor_idx]:
                    au, av = track_result.anchor_points_2d[frame_idx, anchor_idx] * up
                    cv2.circle(img_vis, (int(round(au)), int(round(av))), 6, (255, 0, 0), -1)
        elif track_result.visibility[frame_idx]:
            eu, ev = track_result.points_2d[frame_idx] * up
            cv2.circle(img_vis, (int(round(eu)), int(round(ev))), 7, (255, 0, 0), -1)
            cv2.circle(img_vis, (int(round(eu)), int(round(ev))), 9, (255, 255, 255), 1, cv2.LINE_AA)

        if calib_result.eef_origin_2d_proj is not None and np.all(np.isfinite(calib_result.eef_origin_2d_proj[frame_idx])):
            ou, ov = calib_result.eef_origin_2d_proj[frame_idx] * up
            cv2.circle(img_vis, (int(round(ou)), int(round(ov))), 6, (0, 0, 255), -1)

        # ---- 标定状态横幅 ----
        # invalid: 红底,框不可信; weak: 琥珀底,框仍可参考但偏弱; ok: 无横幅
        if calib_quality == 'invalid':
            bar_h = 30
            banner = img_vis[:bar_h].copy()
            banner[:] = (200, 0, 0)
            img_vis[:bar_h] = cv2.addWeighted(img_vis[:bar_h], 0.25, banner, 0.75, 0.0)
            draw_text(img_vis, "CALIBRATION INVALID - 3D boxes unreliable",
                      (10, 21), (255, 255, 255), 0.55, 1)
        elif calib_quality == 'weak':
            bar_h = 26
            banner = img_vis[:bar_h].copy()
            banner[:] = (0, 150, 220)  # BGR amber/orange
            img_vis[:bar_h] = cv2.addWeighted(img_vis[:bar_h], 0.35, banner, 0.65, 0.0)
            draw_text(img_vis, "calibration weak - sizes approximate",
                      (10, 18), (255, 255, 255), 0.48, 1)

        # ---- Side legend panel ----
        Hc = img_vis.shape[0]
        panel = np.full((Hc, panel_w, 3), 30, dtype=np.uint8)
        y = 26
        draw_text(panel, f"Episode {episode}  (frame {frame_idx})", (10, y), (255, 255, 255), 0.5, 1)
        y += 24
        draw_text(panel, f"calib {quality_report.reprojection_source} "
                  f"{quality_report.reproj_median_px:.1f}px / {quality_report.reproj_95p_px:.1f}px",
                  (10, y), (200, 200, 200), 0.4, 1)
        y += 18
        draw_text(panel, f"tau {calib_result.tau*1000:.0f}ms  scale {calib_result.depth_scale:.2f}  h {calib_result.table_height:.2f}",
                  (10, y), (200, 200, 200), 0.4, 1)
        y += 18
        if calib_quality == 'ok':
            draw_text(panel, "calib: OK", (10, y), (0, 220, 0), 0.4, 1)
        elif calib_quality == 'weak':
            draw_text(panel, "calib: WEAK (boxes shown)", (10, y), (255, 200, 60), 0.4, 1)
            y += 15
            draw_text(panel, " " + ",".join(calib_invalid_reasons), (10, y), (255, 200, 120), 0.34, 1)
        else:
            draw_text(panel, "calib: INVALID", (10, y), (255, 80, 80), 0.42, 1)
            y += 15
            draw_text(panel, " " + ",".join(calib_invalid_reasons), (10, y), (255, 120, 120), 0.34, 1)
        y += 22
        cv2.line(panel, (8, y), (panel_w - 8, y), (90, 90, 90), 1)
        y += 22
        # markers legend
        cv2.circle(panel, (16, y - 4), 5, (255, 0, 0), -1); draw_text(panel, "anchor/EEF", (30, y), (255, 0, 0), 0.4, 1)
        cv2.circle(panel, (150, y - 4), 5, (0, 0, 255), -1); draw_text(panel, "TCP", (164, y), (0, 0, 255), 0.4, 1)
        y += 24
        for color, lines in legend_rows:
            cv2.rectangle(panel, (10, y - 11), (22, y + 1), color, -1)
            cv2.rectangle(panel, (10, y - 11), (22, y + 1), (0, 0, 0), 1)
            draw_text(panel, lines[0], (30, y), color, 0.46, 1)
            y += 18
            for extra in lines[1:]:
                draw_text(panel, extra, (30, y), (210, 210, 210), 0.4, 1)
                y += 17
            y += 8
            if y > Hc - 30:
                break

        return append_side_panel(img_vis, panel)

    if video:
        video_path = output_dir / f"scene_reproj.mp4"
        with RGBVideoWriter(video_path, fps=fps) as writer:
            for fi in range(len(images)):
                canvas = render_frame(images[fi], fi)
                writer.write(canvas)
                if fi == test_frame_idx:
                    save_rgb_image(output_dir / "preview.png", canvas)
        logger.info(f"Saved video: {video_path}")
    else:
        img_vis = render_frame(test_image, test_frame_idx)
        out_path = output_dir / f"scene_obb_frame_{test_frame_idx}.jpg"
        save_rgb_image(out_path, img_vis)
        logger.info(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
