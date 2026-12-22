#!/usr/bin/env python3
"""
GroundingDINO Detection Service Client

DEPRECATED: Use GroundedSAM2Client (grounded_sam2_client.py) instead.
GSAM2 provides both detection and segmentation in a single call.
This module is kept for backward compatibility only.
"""

import warnings
warnings.warn(
    "groundingdino_client is deprecated. Use grounded_sam2_client.GroundedSAM2Client instead.",
    DeprecationWarning,
    stacklevel=2,
)

import numpy as np
import requests
import base64
import io
from typing import List, Tuple, Optional, Dict, Any
import logging


class GroundingDINOClient:
    """GroundingDINO 检测服务客户端"""

    def __init__(self, host: str = 'localhost', port: int = 5053, timeout: int = 30):
        self.base_url = f"http://{host}:{port}"
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)

        # 测试连接
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            if response.status_code == 200:
                self.logger.info(f"Connected to GroundingDINO service at {self.base_url}")
            else:
                self.logger.warning(f"GroundingDINO service health check failed: {response.status_code}")
        except Exception as e:
            self.logger.warning(f"Could not connect to GroundingDINO service: {e}")

    def health_check(self) -> dict:
        """
        健康检查

        Returns:
            dict: 服务状态信息
        """
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            if response.status_code == 200:
                return response.json()
            else:
                return {'status': 'error', 'error': f'HTTP {response.status_code}'}
        except Exception as e:
            return {'status': 'error', 'error': str(e)}

    def encode_image(self, image: np.ndarray) -> str:
        """编码图像为 base64 (PNG格式)

        Note: GroundingDINO service expects PIL Image -> PNG -> base64
        """
        from PIL import Image
        buffer = io.BytesIO()
        # 将 numpy 数组转换为 PIL Image
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        image_pil = Image.fromarray(image)
        # 保存为 PNG 格式
        image_pil.save(buffer, format='PNG')
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode('utf-8')

    def detect(
        self,
        image: np.ndarray,
        text_prompt: str = "robot gripper",
        box_threshold: float = 0.35,
        text_threshold: float = 0.25
    ) -> Dict[str, Any]:
        """
        检测单张图像

        Args:
            image: RGB image (H, W, 3) uint8
            text_prompt: 检测目标的文本描述
            box_threshold: bbox 置信度阈值
            text_threshold: 文本匹配阈值

        Returns:
            {
                'boxes': [[x1, y1, x2, y2], ...],  # xyxy格式，归一化到[0,1]
                'logits': [0.95, ...],  # 置信度分数
                'phrases': ["robot gripper", ...],  # 检测到的短语
                'num_detections': int,
                'image_size': [W, H]  # 图像尺寸
            }
        """
        # 编码图像
        image_b64 = self.encode_image(image)

        # 发送请求
        payload = {
            'image': image_b64,
            'text_prompt': text_prompt,
            'box_threshold': box_threshold,
            'text_threshold': text_threshold
        }

        response = requests.post(
            f"{self.base_url}/detect",
            json=payload,
            timeout=self.timeout
        )

        if response.status_code != 200:
            raise RuntimeError(f"Detection failed: {response.text}")

        result = response.json()

        # 兼容性处理：统一返回格式
        # GroundingDINO service 返回 'logits' 和 'phrases'
        if 'logits' in result and 'scores' not in result:
            result['scores'] = result['logits']  # 添加别名
        if 'phrases' in result and 'labels' not in result:
            result['labels'] = result['phrases']  # 添加别名

        return result

    def batch_detect(
        self,
        images: List[np.ndarray],
        text_prompt: str = "robot gripper",
        box_threshold: float = 0.35,
        text_threshold: float = 0.25
    ) -> Dict[str, Any]:
        """
        批量检测图像

        Args:
            images: List of RGB images (H, W, 3) uint8
            text_prompt: 检测目标的文本描述
            box_threshold: bbox 置信度阈值
            text_threshold: 文本匹配阈值

        Returns:
            {
                'results': [{boxes, scores, labels}, ...],
                'processing_time': 0.456
            }
        """
        # 编码图像
        images_b64 = [self.encode_image(img) for img in images]

        # 发送请求
        payload = {
            'images': images_b64,
            'text_prompt': text_prompt,
            'box_threshold': box_threshold,
            'text_threshold': text_threshold
        }

        response = requests.post(
            f"{self.base_url}/batch_detect",
            json=payload,
            timeout=self.timeout
        )

        if response.status_code != 200:
            raise RuntimeError(f"Batch detection failed: {response.text}")

        return response.json()

    def detect_eef(
        self,
        image: np.ndarray,
        box_threshold: float = 0.2,
        text_threshold: float = 0.15,
        max_box_size: float = 0.5,  # 过滤宽度或高度 > 50% 的框
        min_box_size: float = 0.01  # 过滤太小的框
    ) -> Optional[Tuple[int, int, float]]:
        """
        检测 End-Effector (机械臂末端执行器) 的位置

        Args:
            image: RGB image (H, W, 3) uint8
            box_threshold: bbox 置信度阈值
            text_threshold: 文本匹配阈值
            max_box_size: 过滤掉宽度或高度超过此阈值的框（归一化）
            min_box_size: 过滤掉宽度或高度小于此阈值的框（归一化）

        Returns:
            (center_x, center_y, confidence) or None if not detected
        """
        result = self.detect(
            image,
            text_prompt="robot gripper",
            box_threshold=box_threshold,
            text_threshold=text_threshold
        )

        boxes = result.get('boxes', [])
        # 兼容两种格式：'scores' 或 'logits'
        scores = result.get('scores', result.get('logits', []))

        # 调试日志
        num_det = result.get('num_detections', len(boxes))
        if num_det > 0:
            phrases = result.get('phrases', result.get('labels', []))
            self.logger.debug(f"GroundingDINO raw detections: {num_det}")

        if len(boxes) == 0 or len(scores) == 0:
            return None

        # **后处理过滤**：移除明显的噪声框
        filtered_boxes = []
        filtered_scores = []
        filtered_indices = []

        for i, (box, score) in enumerate(zip(boxes, scores)):
            x1, y1, x2, y2 = box

            # 确保坐标有效（避免负值或超出范围）
            if x1 < 0 or y1 < 0 or x2 > 1.5 or y2 > 1.5:
                continue  # 跳过明显异常的框

            # 限制到[0, 1]范围
            x1 = max(0.0, min(1.0, x1))
            y1 = max(0.0, min(1.0, y1))
            x2 = max(0.0, min(1.0, x2))
            y2 = max(0.0, min(1.0, y2))

            # 计算归一化的宽度和高度
            w = x2 - x1
            h = y2 - y1

            # 过滤太大的框（通常是全图噪声）
            if w > max_box_size or h > max_box_size:
                continue

            # 过滤太小的框
            if w < min_box_size or h < min_box_size:
                continue

            # 过滤几乎是正方形且覆盖整个图像的框（典型噪声）
            aspect_ratio = w / h if h > 0 else 1.0
            if w > 0.9 and h > 0.9 and 0.8 < aspect_ratio < 1.2:
                continue

            filtered_boxes.append([x1, y1, x2, y2])
            filtered_scores.append(score)
            filtered_indices.append(i)

        if len(filtered_boxes) == 0:
            self.logger.warning(f"All {num_det} detections filtered out as noise")
            return None

        self.logger.debug(f"After filtering: {len(filtered_boxes)}/{num_det} boxes remain")

        # 取置信度最高的检测框
        scores_array = np.array(filtered_scores)
        best_idx = np.argmax(scores_array)
        box = filtered_boxes[best_idx]
        score = filtered_scores[best_idx]

        # box 是归一化的 [x1, y1, x2, y2]，转换为像素坐标中心点
        h, w = image.shape[:2]
        x1, y1, x2, y2 = box
        cx = int((x1 + x2) / 2 * w)
        cy = int((y1 + y2) / 2 * h)

        return (cx, cy, float(score))
