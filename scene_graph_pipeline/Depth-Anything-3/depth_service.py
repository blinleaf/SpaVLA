"""
Depth Anything 3 推理服务
运行在端口 5050，提供深度估计 API

Usage:
    # 启动服务
    python depth_service.py --port 5050 --checkpoint /path/to/model

    # 后台运行
    nohup python depth_service.py --port 5050 > depth_service.log 2>&1 &
"""

import os
import sys
import yaml
import argparse
import torch
import numpy as np
import base64
import gc
import io
import threading
import time
from pathlib import Path
from PIL import Image
from flask import Flask, request, jsonify

# 添加 src 目录到路径
SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR / "src"))

from depth_anything_3.api import DepthAnything3

# 全局变量
app = Flask(__name__)
model = None
device = None
inference_lock = threading.Lock()
confidence_observed = None
metric_depth_observed = None


def record_output_capabilities(confidence, is_metric) -> None:
    """Expose what the loaded checkpoint actually returned, not a promise."""
    global confidence_observed, metric_depth_observed
    confidence_observed = confidence is not None
    metric_depth_observed = bool(is_metric)


def load_config(config_path: str = "config.yml") -> dict:
    """加载YAML配置文件"""
    config_file = Path(config_path)
    if not config_file.exists():
        return {}

    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    return config if config else {}


def base64_to_image(base64_str: str) -> Image.Image:
    """将 base64 字符串转换为 PIL Image"""
    img_data = base64.b64decode(base64_str)
    img = Image.open(io.BytesIO(img_data))
    return img


def image_to_base64(image: Image.Image) -> str:
    """将 PIL Image 转换为 base64 字符串"""
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()


def array_to_base64(array: np.ndarray) -> str:
    """Encode an array as an NPY payload without the expensive JSON list."""
    buffered = io.BytesIO()
    np.save(buffered, np.asarray(array, dtype=np.float32), allow_pickle=False)
    return base64.b64encode(buffered.getvalue()).decode("ascii")


def depth_response(
    depth: np.ndarray,
    *,
    confidence: np.ndarray | None = None,
    is_metric: int,
    binary_response: bool,
) -> dict:
    depth = np.asarray(depth, dtype=np.float32)
    result = {
        'shape': list(depth.shape),
        'dtype': str(depth.dtype),
        'min': float(depth.min()),
        'max': float(depth.max()),
        'mean': float(depth.mean()),
        'is_metric': is_metric,
    }
    if binary_response:
        result['depth_base64'] = array_to_base64(depth)
        if confidence is not None:
            result['confidence_base64'] = array_to_base64(confidence)
    else:
        result['depth'] = depth.tolist()
        if confidence is not None:
            result['confidence'] = np.asarray(
                confidence, dtype=np.float32,
            ).tolist()
    return result


def cuda_memory_stats() -> dict:
    if not torch.cuda.is_available() or device is None or device.type != "cuda":
        return {'available': False}
    index = device.index if device.index is not None else torch.cuda.current_device()
    return {
        'available': True,
        'device_index': int(index),
        'allocated_bytes': int(torch.cuda.memory_allocated(index)),
        'reserved_bytes': int(torch.cuda.memory_reserved(index)),
        'peak_allocated_bytes': int(torch.cuda.max_memory_allocated(index)),
        'peak_reserved_bytes': int(torch.cuda.max_memory_reserved(index)),
    }


def infer_independent_depth_batch(images, resolution):
    """Infer independent samples with one transport and exact B=1 forwards.

    ``DepthAnything3.inference(image=[...])`` interprets the list dimension as
    camera views from one scene.  A true tensor batch also changes BF16 kernel
    numerics enough to destabilize downstream calibration on borderline
    episodes.  Decode all images once, then run the exact public single-image
    path back-to-back under one service lock.  This preserves pixel-identical
    depth while removing repeated request and lock handoff gaps.
    """
    predictions = []
    for image in images:
        prediction = model.inference(
            image=[image],
            process_res=resolution,
            process_res_method="upper_bound_resize",
        )
        confidence = getattr(prediction, 'conf', None)
        is_metric = 1 if getattr(prediction, 'is_metric', False) else 0
        record_output_capabilities(confidence, is_metric)
        predictions.append((
            np.asarray(prediction.depth[0], dtype=np.float32),
            (
                np.asarray(confidence[0], dtype=np.float32)
                if confidence is not None else None
            ),
            is_metric,
        ))
    return predictions


@app.route('/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device),
        'independent_batch': True,
        'batch_semantics': 'independent_single_view_exact',
        'max_independent_batch_size': 4,
        'returns_confidence': confidence_observed,
        'confidence_semantics': 'model_native_optional',
        'returns_metric_depth': metric_depth_observed,
    })


@app.route('/memory_stats', methods=['GET'])
def memory_stats():
    return jsonify(cuda_memory_stats())


@app.route('/trim_cache', methods=['POST'])
def trim_cache():
    """Release idle allocator blocks while keeping FP32 weights resident."""
    with inference_lock:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return jsonify({'status': 'ok', **cuda_memory_stats()})


@app.route('/infer', methods=['POST'])
def infer():
    """
    深度推理接口

    Request JSON:
    {
        "image": "base64_encoded_image",
        "resolution": 504  # optional, default from config
    }

    Response JSON:
    {
        "depth": [[...], [...], ...],  # 2D array
        "depth_vis": "base64_encoded_visualization",  # optional
        "shape": [H, W],
        "min": float,
        "max": float,
        "mean": float
    }
    """
    try:
        data = request.get_json()

        if 'image' not in data:
            return jsonify({'error': 'Missing "image" field'}), 400

        # 解析参数
        base64_image = data['image']
        resolution = data.get('resolution', 504)
        return_vis = data.get('return_vis', False)
        binary_response = bool(data.get('binary_response', True))

        # 解码图像
        image = base64_to_image(base64_image)

        # 运行推理
        started_at = time.perf_counter()
        with inference_lock, torch.inference_mode():
            prediction = model.inference(
                image=[image],
                process_res=resolution,
                process_res_method="upper_bound_resize"
            )

        depth = prediction.depth[0]  # [H, W]
        confidence = getattr(prediction, 'conf', None)
        confidence = confidence[0] if confidence is not None else None
        is_metric = 1 if getattr(prediction, 'is_metric', False) else 0
        record_output_capabilities(confidence, is_metric)

        # 构造响应
        response = depth_response(
            depth,
            confidence=confidence,
            is_metric=is_metric,
            binary_response=binary_response,
        )
        response['server_elapsed_ms'] = (
            time.perf_counter() - started_at
        ) * 1000.0

        # 可选：返回可视化
        if return_vis:
            depth_vis = depth.copy()
            depth_vis = (depth_vis - depth_vis.min()) / (depth_vis.max() - depth_vis.min() + 1e-8)
            depth_vis = (depth_vis * 255).astype(np.uint8)
            vis_image = Image.fromarray(depth_vis)
            response['depth_vis'] = image_to_base64(vis_image)

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/batch_infer', methods=['POST'])
def batch_infer():
    """
    批量深度推理接口

    Request JSON:
    {
        "images": ["base64_1", "base64_2", ...],
        "resolution": 504,
        "return_vis": false
    }

    Response JSON:
    {
        "results": [
            {"depth": [[...]], "shape": [H, W], ...},
            ...
        ]
    }
    """
    try:
        data = request.get_json()

        if 'images' not in data:
            return jsonify({'error': 'Missing "images" field'}), 400

        base64_images = data['images']
        resolution = data.get('resolution', 504)
        return_vis = data.get('return_vis', False)
        binary_response = bool(data.get('binary_response', True))

        # 解码所有图像
        images = [base64_to_image(b64) for b64 in base64_images]

        # A list passed to the public DA3 API is a multi-view scene, not an
        # independent batch.  Chunk exact single-view forwards per request.
        max_batch_size = max(
            1,
            min(int(data.get('max_batch_size', 4)), 4),
        )
        started_at = time.perf_counter()
        predictions = []
        with inference_lock, torch.inference_mode():
            for offset in range(0, len(images), max_batch_size):
                predictions.extend(infer_independent_depth_batch(
                    images[offset : offset + max_batch_size],
                    resolution,
                ))

        # 构造响应
        results = []
        for depth, confidence, is_metric in predictions:
            result = depth_response(
                depth,
                confidence=confidence,
                is_metric=is_metric,
                binary_response=binary_response,
            )

            if return_vis:
                depth_vis = depth.copy()
                depth_vis = (depth_vis - depth_vis.min()) / (depth_vis.max() - depth_vis.min() + 1e-8)
                depth_vis = (depth_vis * 255).astype(np.uint8)
                vis_image = Image.fromarray(depth_vis)
                result['depth_vis'] = image_to_base64(vis_image)

            results.append(result)

        return jsonify({
            'results': results,
            'server_elapsed_ms': (
                time.perf_counter() - started_at
            ) * 1000.0,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Depth Anything 3 Inference Service")

    parser.add_argument("--config", type=str, default="config.yml")
    parser.add_argument("--checkpoint", "-c", type=str, default=None)
    parser.add_argument("--port", "-p", type=int, default=5050)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--device", type=str, default=None, choices=["cuda", "cpu", "auto"])
    parser.add_argument("--log-dir", type=str, default="outputs/logs", help="Log directory")

    return parser.parse_args()


def main():
    """主函数"""
    global model, device

    args = parse_args()

    # 创建日志目录
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"depth_service_port{args.port}.log"
    pid_file = log_dir / f"depth_service_port{args.port}.pid"

    # 保存 PID
    with open(pid_file, 'w') as f:
        f.write(str(os.getpid()))

    # 加载配置
    config = load_config(args.config)

    # 获取模型路径
    CHECKPOINT = args.checkpoint or config.get('paths', {}).get('checkpoint') or "weights/depth-anything/DA3METRIC-LARGE"

    # 设备配置
    device_str = args.device or config.get('processing', {}).get('device', 'auto')
    if device_str == 'auto' or device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    print("=" * 70)
    print("Depth Anything 3 Inference Service")
    print("=" * 70)
    print(f"[INFO] Configuration:")
    print(f"  Checkpoint: {CHECKPOINT}")
    print(f"  Device:     {device}")
    print(f"  Host:       {args.host}")
    print(f"  Port:       {args.port}")
    print(f"  Log Dir:    {log_dir}")
    print(f"  Log File:   {log_file}")
    print(f"  PID File:   {pid_file}")
    print(f"  Process ID: {os.getpid()}")
    print("-" * 70)

    # 加载模型
    print(f"\n[INFO] Loading depth model...")
    try:
        model = DepthAnything3.from_pretrained(CHECKPOINT)
        model = model.to(device=device)
        print(f"[INFO] Model loaded successfully on {device}")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        sys.exit(1)

    # 启动服务
    print(f"\n[INFO] Starting service on {args.host}:{args.port}")
    print(f"[INFO] Endpoints:")
    print(f"  - GET  /health       : Health check")
    print(f"  - POST /infer        : Single image inference")
    print(f"  - POST /batch_infer  : Batch image inference")
    print(f"  - GET  /memory_stats : CUDA allocator telemetry")
    print(f"  - POST /trim_cache   : Release idle CUDA allocator cache")
    print("=" * 70)

    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
