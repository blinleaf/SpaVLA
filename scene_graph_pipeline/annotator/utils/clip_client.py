#!/usr/bin/env python3
"""
CLIP Verification Service Client
"""

import numpy as np
import requests
import base64
import io
from typing import List, Tuple, Optional, Dict, Any, Union
from PIL import Image
import logging


class CLIPClient:
    """CLIP验证服务客户端"""

    def __init__(self, host: str = 'localhost', port: int = 5054, timeout: int = 30):
        self.base_url = f"http://{host}:{port}"
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)

        # 测试连接
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
            if response.status_code == 200:
                info = response.json()
                self.logger.info(f"Connected to CLIP service at {self.base_url}")
                self.logger.info(f"  Model: {info.get('model')}")
                self.logger.info(f"  Device: {info.get('device')}")
            else:
                self.logger.warning(f"CLIP service health check failed: {response.status_code}")
        except Exception as e:
            self.logger.warning(f"Could not connect to CLIP service: {e}")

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
        """编码图像为base64 (PNG格式)"""
        buffer = io.BytesIO()
        # 将numpy数组转换为PIL Image
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        image_pil = Image.fromarray(image)
        # 保存为PNG格式
        image_pil.save(buffer, format='PNG')
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode('utf-8')

    def verify(
        self,
        image: np.ndarray,
        text: str,
        return_logit: bool = False
    ) -> float:
        """
        验证单个图像与文本的匹配度

        Args:
            image: RGB图像 (H, W, 3) uint8
            text: 文本描述
            return_logit: 是否返回原始logit

        Returns:
            相似度分数 (0-1之间)
        """
        # 编码图像
        image_b64 = self.encode_image(image)

        # 发送请求
        payload = {
            'image': image_b64,
            'text': text,
            'return_logit': return_logit
        }

        response = requests.post(
            f"{self.base_url}/verify",
            json=payload,
            timeout=self.timeout
        )

        if response.status_code != 200:
            raise RuntimeError(f"Verification failed: {response.text}")

        result = response.json()
        return result['similarity']

    def batch_verify(
        self,
        images: List[np.ndarray],
        texts: List[str],
        return_matrix: bool = False
    ) -> Union[List[float], np.ndarray]:
        """
        批量验证多个图像和文本

        Args:
            images: 图像列表
            texts: 文本列表
            return_matrix: 是否返回完整相似度矩阵

        Returns:
            如果return_matrix=True: (N_images, N_texts) 相似度矩阵
            如果return_matrix=False: 对角线相似度列表 [score1, score2, ...]
        """
        # 编码图像
        images_b64 = [self.encode_image(img) for img in images]

        # 发送请求
        payload = {
            'images': images_b64,
            'texts': texts,
            'return_matrix': return_matrix
        }

        response = requests.post(
            f"{self.base_url}/batch_verify",
            json=payload,
            timeout=self.timeout
        )

        if response.status_code != 200:
            raise RuntimeError(f"Batch verification failed: {response.text}")

        result = response.json()

        if return_matrix:
            return np.array(result['similarity_matrix'])
        else:
            return result['similarities']

    def filter_detections(
        self,
        image: np.ndarray,
        boxes: List[List[float]],
        labels: List[str],
        masks: Optional[List[np.ndarray]] = None,
        threshold: float = 0.25,
        use_masks: bool = True
    ) -> Tuple[List[int], List[float]]:
        """
        过滤检测结果，保留CLIP相似度高于阈值的实例

        Args:
            image: 原始图像 (H, W, 3)
            boxes: bbox列表 [[x1, y1, x2, y2], ...]
            labels: 标签列表 ["cup", "plate", ...]
            masks: mask列表（可选）
            threshold: CLIP相似度阈值
            use_masks: 是否使用mask裁剪

        Returns:
            (valid_indices, scores): 保留的实例索引和分数
        """
        # 编码图像
        image_b64 = self.encode_image(image)

        # 编码masks（如果有）
        masks_b64 = None
        if masks is not None:
            masks_b64 = [self.encode_image(mask) for mask in masks]

        # 发送请求
        payload = {
            'image': image_b64,
            'boxes': boxes,
            'labels': labels,
            'masks': masks_b64,
            'threshold': threshold,
            'use_masks': use_masks
        }

        response = requests.post(
            f"{self.base_url}/filter_detections",
            json=payload,
            timeout=self.timeout
        )

        if response.status_code != 200:
            raise RuntimeError(f"Filter detections failed: {response.text}")

        result = response.json()
        return result['valid_indices'], result['scores']

    def rank_labels(
        self,
        image: np.ndarray,
        candidate_labels: List[str],
        top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        对候选标签进行排序

        Args:
            image: 图像
            candidate_labels: 候选标签列表
            top_k: 返回前k个最匹配的标签

        Returns:
            [(label1, score1), (label2, score2), ...] 按相似度降序
        """
        # 编码图像
        image_b64 = self.encode_image(image)

        # 发送请求
        payload = {
            'image': image_b64,
            'candidate_labels': candidate_labels,
            'top_k': top_k
        }

        response = requests.post(
            f"{self.base_url}/rank_labels",
            json=payload,
            timeout=self.timeout
        )

        if response.status_code != 200:
            raise RuntimeError(f"Rank labels failed: {response.text}")

        result = response.json()
        ranked = [(item['label'], item['score']) for item in result['ranked_labels']]
        return ranked


if __name__ == "__main__":
    # 简单测试
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("CLIP Client Test")
    print("=" * 60)

    # 创建客户端
    client = CLIPClient(host='localhost', port=5054)

    # 健康检查
    health = client.health_check()
    print(f"\nHealth check: {health}")

    if health.get('status') == 'healthy':
        # 测试图像
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        # 测试单个验证
        print("\n[1] Testing single verification...")
        score = client.verify(test_image, "a photo of a cat")
        print(f"    Score: {score:.3f}")

        # 测试批量验证
        print("\n[2] Testing batch verification...")
        scores = client.batch_verify(
            [test_image, test_image],
            ["a cat", "a dog"]
        )
        print(f"    Scores: {[f'{s:.3f}' for s in scores]}")

        # 测试标签排序
        print("\n[3] Testing label ranking...")
        ranked = client.rank_labels(
            test_image,
            ["cat", "dog", "bird", "fish"],
            top_k=3
        )
        print(f"    Ranked: {[(l, f'{s:.3f}') for l, s in ranked]}")

        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)
    else:
        print("\n⚠️  CLIP service not available, skipping tests")
        print("   Start the service with: python clip_service.py")
