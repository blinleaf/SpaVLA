#!/usr/bin/env python3
"""
CoTracker3 Tracking Service
提供 HTTP API 接口的点追踪服务

Usage:
    python services/cotracker_service.py --port 5051 --device cuda

API:
    POST /track
        Input: {
            "video": base64_encoded_video_array,  # (T, H, W, C)
            "queries": [[t, x, y], ...],  # 查询点列表
            "backward_tracking": true
        }
        Output: {
            "tracks": [...],  # (T, N, 2)
            "visibility": [...],  # (T, N)
            "processing_time": 1.23
        }

    GET /health
        Output: {"status": "ok", "model": "cotracker3", "device": "cuda"}
"""

import os
import sys
import argparse
import time
import logging
import numpy as np
import torch
from pathlib import Path
from flask import Flask, request, jsonify
import base64
import gc
import io
import threading

# Add parent and CoTracker to path
sys.path.insert(0, str(Path(__file__).parent.parent))
COTRACKER_PATH = Path(os.environ.get("COTRACKER_ROOT", "co-tracker"))
if COTRACKER_PATH.exists():
    sys.path.insert(0, str(COTRACKER_PATH))

from cotracker.predictor import CoTrackerPredictor

app = Flask(__name__)

# 全局变量
cotracker_model = None
device = None
logger = None
inference_lock = threading.Lock()


def cuda_memory_stats():
    if not torch.cuda.is_available() or not str(device).startswith("cuda"):
        return {'available': False}
    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    return {
        'available': True,
        'device_index': int(index),
        'allocated_bytes': int(torch.cuda.memory_allocated(index)),
        'reserved_bytes': int(torch.cuda.memory_reserved(index)),
        'peak_allocated_bytes': int(torch.cuda.max_memory_allocated(index)),
        'peak_reserved_bytes': int(torch.cuda.max_memory_reserved(index)),
    }


def initialize_model(device_name: str, checkpoint_path: str):
    """初始化 CoTracker3 模型"""
    global cotracker_model, device, logger

    device = device_name
    logger.info(f"Loading CoTracker3 on {device}...")
    logger.info(f"  Checkpoint: {checkpoint_path}")

    try:
        cotracker_model = CoTrackerPredictor(checkpoint=checkpoint_path)
        cotracker_model = cotracker_model.to(device)
        logger.info("  ✓ CoTracker3 loaded successfully")

        # 预热
        logger.info("  Warming up model...")
        dummy_video = torch.randn(1, 10, 3, 180, 320).to(device)
        dummy_queries = torch.tensor([[[0, 160, 90]]]).float().to(device)
        with torch.inference_mode():
            _ = cotracker_model(dummy_video, queries=dummy_queries)
        del dummy_video, dummy_queries, _
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("  ✓ Model ready")
        return True

    except Exception as e:
        logger.error(f"  ✗ Failed to load CoTracker3: {e}")
        return False


@app.route('/health', methods=['GET'])
def health_check():
    """健康检查"""
    if cotracker_model is None:
        return jsonify({
            'status': 'error',
            'message': 'Model not loaded'
        }), 503

    return jsonify({
        'status': 'ok',
        'service': 'cotracker3',
        'device': device,
        'version': '3.0'
    })


@app.route('/memory_stats', methods=['GET'])
def memory_stats():
    return jsonify(cuda_memory_stats())


@app.route('/trim_cache', methods=['POST'])
def trim_cache():
    """Drop the large idle CoTracker activation cache, not FP32 weights."""
    with inference_lock:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return jsonify({'status': 'ok', **cuda_memory_stats()})


@app.route('/track', methods=['POST'])
def track_points():
    """
    点追踪 API

    Input JSON:
    {
        "video": [[...], ...],  # (T, H, W, C) numpy array as nested list
        "queries": [[t, x, y], ...],  # Query points
        "backward_tracking": true/false,
        "grid_size": 0  # 0 = only track queries
    }

    Output JSON:
    {
        "tracks": [...],  # (T, N, 2)
        "visibility": [...],  # (T, N)
        "processing_time": 1.23,
        "num_frames": T,
        "num_points": N
    }
    """
    global cotracker_model, device, logger

    if cotracker_model is None:
        return jsonify({
            'error': 'Model not loaded'
        }), 503

    try:
        start_time = time.time()
        data = request.get_json()

        # 解析输入（支持二进制模式）
        if 'video_base64' in data:
            # 二进制传输模式（推荐）
            video_bytes = base64.b64decode(data['video_base64'])
            video_array = np.load(io.BytesIO(video_bytes))

            queries_bytes = base64.b64decode(data['queries_base64'])
            queries = np.load(io.BytesIO(queries_bytes))
        else:
            # JSON 传输模式（兼容旧版，慢）
            video_array = np.array(data['video'], dtype=np.uint8)  # (T, H, W, C)
            queries = np.array(data['queries'], dtype=np.float32)  # (N, 3)

        backward_tracking = data.get('backward_tracking', True)
        grid_size = data.get('grid_size', 0)
        binary_response = data.get('binary_response', False)

        logger.info(f"Tracking request: video={video_array.shape}, queries={queries.shape}")

        inference_start = time.time()
        # Flask remains threaded for fast decode/encode, but only one CUDA
        # forward may allocate at a time on the shared card.
        with inference_lock, torch.inference_mode():
            video_tensor = torch.from_numpy(video_array).float()
            video_tensor = video_tensor.permute(0, 3, 1, 2)
            video_tensor = video_tensor.unsqueeze(0).to(device)
            queries_tensor = torch.from_numpy(queries).unsqueeze(0).to(device)
            pred_tracks, pred_visibility = cotracker_model(
                video_tensor,
                queries=queries_tensor,
                backward_tracking=backward_tracking,
                grid_size=grid_size
            )
            tracks_np = pred_tracks[0].detach().cpu().numpy()
            visibility_np = pred_visibility[0].detach().cpu().numpy()
            del (
                video_tensor,
                queries_tensor,
                pred_tracks,
                pred_visibility,
            )

        inference_time = time.time() - inference_start
        processing_time = time.time() - start_time

        logger.info(f"  ✓ Inference: {inference_time:.3f}s, Total: {processing_time:.3f}s")

        # 返回结果（支持二进制模式）
        if binary_response:
            # 二进制响应
            tracks_io = io.BytesIO()
            np.save(tracks_io, tracks_np)
            tracks_b64 = base64.b64encode(tracks_io.getvalue()).decode('utf-8')

            vis_io = io.BytesIO()
            np.save(vis_io, visibility_np)
            vis_b64 = base64.b64encode(vis_io.getvalue()).decode('utf-8')

            return jsonify({
                'tracks_base64': tracks_b64,
                'visibility_base64': vis_b64,
                'processing_time': processing_time,
                'inference_time': inference_time,
                'num_frames': video_array.shape[0],
                'num_points': queries.shape[0]
            })
        else:
            # JSON 响应
            return jsonify({
                'tracks': tracks_np.tolist(),
                'visibility': visibility_np.tolist(),
                'processing_time': processing_time,
                'inference_time': inference_time,
                'num_frames': video_array.shape[0],
                'num_points': queries.shape[0]
            })

    except Exception as e:
        logger.error(f"Tracking error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': str(e)
        }), 500


@app.route('/track_batch', methods=['POST'])
def track_batch():
    """
    批量追踪 API（处理多个episode）

    Input JSON:
    {
        "videos": [video1, video2, ...],  # 多个视频
        "queries": [queries1, queries2, ...],  # 每个视频的查询点
        "backward_tracking": true
    }
    """
    global cotracker_model, device, logger

    if cotracker_model is None:
        return jsonify({'error': 'Model not loaded'}), 503

    try:
        data = request.get_json()
        videos = data['videos']
        queries_list = data['queries']
        backward_tracking = data.get('backward_tracking', True)

        results = []
        total_start = time.time()

        for i, (video_data, queries_data) in enumerate(zip(videos, queries_list)):
            video_array = np.array(video_data, dtype=np.uint8)
            queries = np.array(queries_data, dtype=np.float32)

            # Serialize GPU allocations across videos/services. Different
            # video lengths cannot be padded cheaply without wasting memory.
            with inference_lock, torch.inference_mode():
                video_tensor = torch.from_numpy(video_array).float()
                video_tensor = video_tensor.permute(
                    0, 3, 1, 2
                ).unsqueeze(0).to(device)
                queries_tensor = torch.from_numpy(
                    queries
                ).unsqueeze(0).to(device)
                pred_tracks, pred_visibility = cotracker_model(
                    video_tensor,
                    queries=queries_tensor,
                    backward_tracking=backward_tracking
                )
                tracks_np = pred_tracks[0].detach().cpu().numpy()
                visibility_np = pred_visibility[0].detach().cpu().numpy()
                del (
                    video_tensor,
                    queries_tensor,
                    pred_tracks,
                    pred_visibility,
                )
            results.append({
                'tracks': tracks_np.tolist(),
                'visibility': visibility_np.tolist(),
            })

        total_time = time.time() - total_start

        return jsonify({
            'results': results,
            'total_processing_time': total_time,
            'num_videos': len(videos)
        })

    except Exception as e:
        logger.error(f"Batch tracking error: {e}")
        return jsonify({'error': str(e)}), 500


def main():
    global logger

    parser = argparse.ArgumentParser(description="CoTracker3 Tracking Service")
    parser.add_argument("--port", type=int, default=5051, help="Server port")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--checkpoint", type=str,
                       default="weights/cotracker3/scaled_offline.pth",
                       help="Model checkpoint path")
    parser.add_argument("--log-level", type=str, default="INFO", help="Log level")
    args = parser.parse_args()

    # 设置日志
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger("CoTrackerService")

    # 初始化模型
    logger.info("="*70)
    logger.info("CoTracker3 Tracking Service")
    logger.info("="*70)

    if not initialize_model(args.device, args.checkpoint):
        logger.error("Failed to initialize model. Exiting.")
        sys.exit(1)

    # 启动服务
    logger.info(f"\nStarting server on {args.host}:{args.port}")
    logger.info(f"API endpoints:")
    logger.info(f"  GET  /health")
    logger.info(f"  POST /track")
    logger.info(f"  POST /track_batch")
    logger.info(f"  GET  /memory_stats")
    logger.info(f"  POST /trim_cache")
    logger.info("="*70)

    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
