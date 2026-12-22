#!/usr/bin/env python
"""
测试Fractal数据集的Metric Estimation Pipeline

Pipeline流程：
1. 加载Fractal episode数据（单视角RGB + 8D state）
2. DA3深度估计
3. EEF depth尺度校正
4. Grounded SAM2物体分割
5. Metric estimation（计算物体L×W×H）

环境: scene_graph_pipeline
"""

import sys
from pathlib import Path
import argparse
import numpy as np
from datetime import datetime
from PIL import Image

# 添加路径
ANNOTATOR_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ANNOTATOR_ROOT))
sys.path.insert(0, str(ANNOTATOR_ROOT.parent))

from annotator.utils.logger import setup_logger
from annotator.utils.depth_client import DepthClient
from annotator.utils.grounded_sam2_client import GroundedSAM2Client
from annotator.pipeline.metric_3d.depth_corrector import DepthCorrector
from annotator.pipeline.metric_3d.object_segmenter import ObjectSegmenter
from annotator.pipeline.metric_3d.metric_estimator import MetricEstimator
from annotator.datasets.lerobot.loader import LeRobotLoader


def main():
    parser = argparse.ArgumentParser(description="Test Fractal metric estimation pipeline")
    parser.add_argument("--episode", type=int, default=0, help="Episode index")
    parser.add_argument("--max-frames", type=int, default=15, help="Max frames to process")
    parser.add_argument("--objects", nargs="+", default=["gripper", "bowl", "cup"],
                       help="Object text prompts for segmentation")

    args = parser.parse_args()

    logger = setup_logger(__file__)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(f"outputs/0_useful/fractal_metric_test_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("="*80)
    logger.info("Fractal Metric Estimation Pipeline Test")
    logger.info("="*80)
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Episode: {args.episode}")
    logger.info(f"Object prompts: {args.objects}")

    data_dir = "data/fractal20220817_data_0.1.0_lerobot"
    image_key = "observation.images.image"

    # ========================================================================
    # Step 1: 加载Fractal episode
    # ========================================================================
    logger.info(f"\n{'='*80}")
    logger.info("Step 1: Loading Fractal Episode")
    logger.info("="*80)

    loader = LeRobotLoader(data_dir, image_key=image_key, verbose=False)
    loader.load()

    images = []
    states = []

    for step in loader.iter_episode(args.episode):
        images.append(step['image'])
        states.append(step['state'])
        if len(images) >= args.max_frames:
            break

    states = np.array(states)
    logger.info(f"  ✓ Loaded {len(images)} frames")
    logger.info(f"    Image size: {images[0].size}")
    logger.info(f"    States: {states.shape}")
    logger.info(f"    State range: [{states.min():.3f}, {states.max():.3f}]")

    # ========================================================================
    # Step 2: DA3深度估计
    # ========================================================================
    logger.info(f"\n{'='*80}")
    logger.info("Step 2: DA3 Depth Estimation")
    logger.info("="*80)

    depth_client = DepthClient(host="localhost", port=5050)

    # 检查服务是否可用
    if not depth_client.is_available():
        logger.error("❌ DA3 Depth service is not available!")
        logger.error("Please start the service first:")
        logger.error("  cd ./Depth-Anything-3")
        logger.error("  nohup python depth_service.py --port 5050 > depth_service.log 2>&1 &")
        return

    depth_maps = []
    for idx, image in enumerate(images):
        logger.info(f"  Estimating depth for frame {idx}...")
        result = depth_client.infer(image, resolution=518, return_vis=False)
        depth = result['depth']
        depth_maps.append(depth)
        logger.info(f"    Depth shape: {depth.shape}, range: [{depth.min():.3f}, {depth.max():.3f}]")

        if idx >= 2:  # 只估计前3帧作为演示
            break

    logger.info(f"  ✓ Estimated depth for {len(depth_maps)} frames")

    # ========================================================================
    # Step 3: 使用DA3深度（跳过尺度校正，Fractal无标定数据）
    # ========================================================================
    logger.info(f"\n{'='*80}")
    logger.info("Step 3: Using DA3 Depth (Skip Scale Correction for Fractal)")
    logger.info("="*80)

    logger.info("  Note: Fractal dataset does not have camera calibration data")
    logger.info("  Using DA3 depth estimates directly without EEF-based correction")

    # 直接使用DA3的depth作为corrected depth
    corrected_depths = depth_maps

    # ========================================================================
    # Step 4: Grounded SAM2物体分割
    # ========================================================================
    logger.info(f"\n{'='*80}")
    logger.info("Step 4: Object Segmentation (Grounded SAM2)")
    logger.info("="*80)

    gsam2_client = GroundedSAM2Client(socket_path="/tmp/gsam2_hf.sock")
    object_segmenter = ObjectSegmenter(gsam2_client, logger)

    try:
        seg_result = object_segmenter.segment_objects(
            images=images[:len(corrected_depths)],
            text_prompts=args.objects,
            camera_name="fractal_camera",
            box_threshold=0.25,
            text_threshold=0.20,
            track_confidence=0.5
        )

        logger.info(f"  ✓ Segmented {len(seg_result.tracks)} objects")

        # 可视化分割结果
        seg_vis_dir = output_dir / "segmentation"
        object_segmenter.visualize_segmentation(
            images[:len(corrected_depths)], seg_result, seg_vis_dir, max_frames=5
        )

    except Exception as e:
        logger.error(f"  ❌ Segmentation failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # ========================================================================
    # Step 5: Note about Metric Estimation
    # ========================================================================
    logger.info(f"\n{'='*80}")
    logger.info("Step 5: Metric Estimation (Skipped for Fractal)")
    logger.info("="*80)

    logger.info("  Note: Fractal dataset lacks camera calibration (intrinsics/extrinsics)")
    logger.info("  Cannot perform accurate 3D metric estimation without camera parameters")
    logger.info("  Metric estimation requires:")
    logger.info("    - Camera intrinsics (K) for depth unprojection")
    logger.info("    - Camera extrinsics (R, t) for world coordinate transformation")
    logger.info("  ")
    logger.info("  ✓ Fractal pipeline test completed:")
    logger.info("    - Data loading: PASS")
    logger.info("    - DA3 depth estimation: PASS")
    logger.info("    - Object segmentation: PASS")
    logger.info("    - Metric estimation: SKIPPED (no camera params)")

    logger.info(f"\n{'='*80}")
    logger.info("✓ Fractal Metric Estimation Test Completed!")
    logger.info("="*80)
    logger.info(f"Results saved to: {output_dir}")
    logger.info("")
    logger.info("Next steps:")
    logger.info("  - Test DROID dataset (has camera calibration data)")
    logger.info("  - DROID has 3 camera views + full calibration")
    logger.info("  - Can perform full metric estimation pipeline")


if __name__ == "__main__":
    main()
