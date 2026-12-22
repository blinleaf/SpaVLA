"""
GroundingDINO 推理服务 (HuggingFace版本)
使用transformers库加载IDEA-Research/grounding-dino-base模型
"""

import os
import sys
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
import logging

# 导入transformers
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

# 全局变量
app = Flask(__name__)
model = None
processor = None
device = None
inference_lock = threading.Lock()

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_model(model_path, device_name):
    """加载 HuggingFace GroundingDINO 模型"""
    logger.info(f"Loading HuggingFace model from {model_path}")
    logger.info(f"Device: {device_name}")

    # 加载processor和model
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_path)
    model = model.to(device_name)
    model = model.eval()

    logger.info("Model loaded successfully!")
    return model, processor


def base64_to_image(base64_str: str) -> Image.Image:
    """将 base64 字符串转换为 PIL Image"""
    img_data = base64.b64decode(base64_str)
    img = Image.open(io.BytesIO(img_data)).convert("RGB")
    return img


def _normalize_prompt(text_prompt: str) -> str:
    text_prompt = str(text_prompt).strip()
    return text_prompt if text_prompt.endswith('.') else text_prompt + '.'


def _serialize_detection(result, original_size):
    boxes = result['boxes'].detach().cpu().numpy()
    scores = result['scores'].detach().cpu().numpy()
    labels = [str(label) for label in result['labels']]
    w, h = original_size
    scale = np.asarray([w, h, w, h], dtype=np.float32)
    normalized = np.clip(boxes / scale, 0.0, 1.0).tolist()
    return {
        'boxes': normalized,
        'logits': scores.tolist(),
        'phrases': labels,
        'num_detections': len(normalized),
        'image_size': [w, h],
    }


def run_detection_batch(
    images,
    prompts,
    *,
    box_threshold,
    text_threshold,
):
    """Run a real HuggingFace batch instead of recursively calling /detect."""
    prompts = [_normalize_prompt(prompt) for prompt in prompts]
    target_sizes = [image.size[::-1] for image in images]
    with inference_lock, torch.inference_mode():
        inputs = processor(
            images=images,
            text=prompts,
            padding=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}
        outputs = model(**inputs)
        processed = processor.post_process_grounded_object_detection(
            outputs,
            inputs['input_ids'],
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=target_sizes,
        )
    serialized = [
        _serialize_detection(result, image.size)
        for result, image in zip(processed, images)
    ]
    del inputs, outputs, processed
    return serialized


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


@app.route('/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device),
        'model_type': 'HuggingFace'
    })


@app.route('/memory_stats', methods=['GET'])
def memory_stats():
    return jsonify(cuda_memory_stats())


@app.route('/trim_cache', methods=['POST'])
def trim_cache():
    with inference_lock:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return jsonify({'status': 'ok', **cuda_memory_stats()})


@app.route('/detect', methods=['POST'])
def detect():
    """
    目标检测接口

    Request JSON:
    {
        "image": "base64_encoded_image",
        "text_prompt": "cat . dog .",
        "box_threshold": 0.35,  # optional, default 0.35
        "text_threshold": 0.25  # optional, default 0.25
    }

    Response JSON:
    {
        "boxes": [[x1, y1, x2, y2], ...],  # normalized 0-1
        "logits": [score1, score2, ...],
        "phrases": ["cat", "dog", ...],
        "num_detections": int
    }
    """
    try:
        data = request.get_json()

        if 'image' not in data:
            return jsonify({'error': 'Missing "image" field'}), 400
        if 'text_prompt' not in data:
            return jsonify({'error': 'Missing "text_prompt" field'}), 400

        # 解析参数
        image_b64 = data['image']
        text_prompt = data['text_prompt']
        box_threshold = data.get('box_threshold', 0.35)
        text_threshold = data.get('text_threshold', 0.25)

        image_pil = base64_to_image(image_b64)
        started_at = time.perf_counter()
        result = run_detection_batch(
            [image_pil],
            [text_prompt],
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )[0]
        result['server_elapsed_ms'] = (
            time.perf_counter() - started_at
        ) * 1000.0
        logger.info(
            "Detected %d objects for prompt: '%s'",
            result['num_detections'],
            text_prompt,
        )
        return jsonify(result)

    except Exception as e:
        logger.error(f"Error during detection: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/batch_detect', methods=['POST'])
def batch_detect():
    """
    批量检测接口
    """
    try:
        data = request.get_json()

        if 'images' not in data:
            return jsonify({'error': 'Missing "images" field'}), 400
        if 'text_prompt' not in data:
            return jsonify({'error': 'Missing "text_prompt" field'}), 400

        images_b64 = data['images']
        text_prompt = data['text_prompt']
        box_threshold = data.get('box_threshold', 0.35)
        text_threshold = data.get('text_threshold', 0.25)
        images = [base64_to_image(value) for value in images_b64]
        if isinstance(text_prompt, list):
            prompts = [str(value) for value in text_prompt]
            if len(prompts) != len(images):
                return jsonify({
                    'error': 'text_prompt list length must equal images length'
                }), 400
        else:
            prompts = [str(text_prompt)] * len(images)

        # FP32 activation peaks grow quickly.  Four gives useful tensor-core
        # occupancy on the 46 GiB deployment while retaining OOM headroom.
        chunk_size = max(1, min(int(data.get('max_batch_size', 4)), 4))
        started_at = time.perf_counter()
        results = []
        for offset in range(0, len(images), chunk_size):
            results.extend(run_detection_batch(
                images[offset:offset + chunk_size],
                prompts[offset:offset + chunk_size],
                box_threshold=box_threshold,
                text_threshold=text_threshold,
            ))

        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        logger.info(
            "Batch processed %d images in %.1fms",
            len(images),
            elapsed_ms,
        )
        return jsonify({
            'results': results,
            'server_elapsed_ms': elapsed_ms,
        })

    except Exception as e:
        logger.error(f"Error during batch detection: {str(e)}", exc_info=True)
        return jsonify({'error': str(e)}), 500


def main():
    parser = argparse.ArgumentParser(description='GroundingDINO HuggingFace Inference Service')
    parser.add_argument('--port', type=int, default=5053, help='Service port')
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to HuggingFace model directory')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Service host')

    args = parser.parse_args()

    # 设置 GPU
    global device
    if torch.cuda.is_available():
        device = f'cuda:{args.gpu}'
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        logger.info(f"Using GPU: {args.gpu}")
    else:
        device = 'cpu'
        logger.warning("CUDA not available, using CPU")

    # 加载模型
    global model, processor
    model, processor = load_model(args.model_path, device)

    # 启动服务
    logger.info(f"Starting GroundingDINO HuggingFace service on {args.host}:{args.port}")
    logger.info(f"Health check: http://{args.host}:{args.port}/health")
    logger.info(f"Detection endpoint: http://{args.host}:{args.port}/detect")

    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == '__main__':
    main()
