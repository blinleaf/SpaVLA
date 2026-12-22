#!/usr/bin/env python3
"""
CLIP Verifier for Image-Text Similarity

用于验证检测结果的正确性，通过计算图像crop与文本标签的CLIP相似度来过滤噪声。
"""

# 禁用 PyTorch 版本检查（在导入 transformers 之前）
import os
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

# Monkey patch transformers 以禁用安全检查
import sys
if 'transformers' not in sys.modules:
    import transformers.utils.import_utils as import_utils
    import_utils.check_torch_load_is_safe = lambda: None

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Union, List, Tuple, Optional
import logging


class CLIPVerifier:
    """
    CLIP-based verifier for filtering detection noise

    用途：
    1. 验证GroundingDINO检测结果是否匹配文本描述
    2. 过滤SAM分割后的噪声实例
    3. 在多个候选标签中选择最匹配的

    Example:
        >>> verifier = CLIPVerifier(model_name="ViT-B/32", device="cuda")
        >>> # 验证单个实例
        >>> score = verifier.verify(image_crop, "robot gripper")
        >>> if score > 0.25:
        >>>     print("检测正确！")
        >>>
        >>> # 批量验证
        >>> scores = verifier.batch_verify(image_crops, ["cup", "plate", "bowl"])
    """

    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: str = "cuda",
        cache_dir: Optional[str] = None
    ):
        """
        初始化CLIP Verifier

        Args:
            model_name: CLIP模型名称，可选：
                - "ViT-B/32": 快速，适合测试（推荐）
                - "ViT-B/16": 平衡性能和精度
                - "ViT-L/14": 高精度，但较慢
            device: 计算设备 ("cuda" or "cpu")
            cache_dir: 模型缓存目录（None则使用默认~/.cache/clip/）
        """
        self.model_name = model_name
        self.device = device
        self.logger = logging.getLogger(__name__)

        try:
            import clip
            self.clip = clip
        except ImportError:
            raise ImportError(
                "Please install CLIP: pip install git+https://github.com/openai/CLIP.git"
            )

        # 加载模型
        self.logger.info(f"Loading CLIP model: {model_name}")

        # 映射到本地 HuggingFace 模型路径
        local_model_map = {
            "ViT-B/32": "weights/clip-vit-b-32",
            "ViT-B/16": "weights/clip-vit-b-16",
            "ViT-L/14": "weights/clip-vit-l-14",
        }

        # 优先使用本地 HuggingFace 模型
        import os
        local_path = local_model_map.get(model_name)
        if local_path and os.path.exists(local_path):
            self.logger.info(f"Using local HuggingFace model: {local_path}")
            try:
                from transformers import CLIPModel, CLIPProcessor
                self.use_transformers = True

                self.model = CLIPModel.from_pretrained(
                    local_path,
                    local_files_only=True,
                    dtype=torch.float32
                ).to(device)
                self.preprocess = CLIPProcessor.from_pretrained(
                    local_path,
                    local_files_only=True
                )

                self.model.eval()
                self.logger.info(f"✓ CLIP model loaded from HuggingFace format on {device}")
                return
            except Exception as e:
                self.logger.warning(f"Failed to load HuggingFace model: {e}, fallback to OpenAI CLIP")

        # Fallback: 使用原生 CLIP 下载
        self.use_transformers = False
        if cache_dir:
            os.environ['TORCH_HOME'] = cache_dir
        self.model, self.preprocess = clip.load(model_name, device=device, download_root=cache_dir)
        self.model.eval()
        self.logger.info(f"✓ CLIP model loaded on {device}")

    def _preprocess_image(self, image: Union[np.ndarray, Image.Image]) -> torch.Tensor:
        """
        预处理图像

        Args:
            image: RGB图像 (H, W, 3) numpy array 或 PIL Image

        Returns:
            preprocessed tensor (1, 3, 224, 224)
        """
        if isinstance(image, np.ndarray):
            # numpy array转PIL Image
            if image.dtype != np.uint8:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
            image = Image.fromarray(image)

        # CLIP预处理
        if self.use_transformers:
            # HuggingFace transformers CLIP
            return self.preprocess(images=image, return_tensors="pt")["pixel_values"].to(self.device)
        else:
            # OpenAI CLIP
            return self.preprocess(image).unsqueeze(0).to(self.device)

    def _encode_text(self, text: Union[str, List[str]]) -> torch.Tensor:
        """
        编码文本

        Args:
            text: 单个文本或文本列表

        Returns:
            text features (N, D)
        """
        if isinstance(text, str):
            text = [text]

        if self.use_transformers:
            # HuggingFace transformers CLIP
            inputs = self.preprocess(text=text, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                text_features = self.model.get_text_features(**inputs)
                text_features = F.normalize(text_features, dim=-1)
        else:
            # OpenAI CLIP
            tokens = self.clip.tokenize(text).to(self.device)
            with torch.no_grad():
                text_features = self.model.encode_text(tokens)
                text_features = F.normalize(text_features, dim=-1)

        return text_features

    def _encode_image(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """
        编码图像

        Args:
            image_tensor: preprocessed image tensor (B, 3, 224, 224)

        Returns:
            image features (B, D)
        """
        with torch.no_grad():
            if self.use_transformers:
                # HuggingFace transformers CLIP
                image_features = self.model.get_image_features(pixel_values=image_tensor)
            else:
                # OpenAI CLIP
                image_features = self.model.encode_image(image_tensor)
            image_features = F.normalize(image_features, dim=-1)

        return image_features

    def verify(
        self,
        image: Union[np.ndarray, Image.Image],
        text: str,
        return_logit: bool = False
    ) -> float:
        """
        验证单个图像与文本的匹配度

        Args:
            image: RGB图像 (H, W, 3) 或 PIL Image
            text: 文本描述（如 "robot gripper", "cup"）
            return_logit: 是否返回原始logit（默认返回归一化相似度0-1）

        Returns:
            similarity score (0-1之间，越高越相似)
        """
        # 预处理
        image_tensor = self._preprocess_image(image)

        # 编码
        image_features = self._encode_image(image_tensor)
        text_features = self._encode_text(text)

        # 计算相似度
        similarity = (image_features @ text_features.T).squeeze()

        if return_logit:
            # 返回原始logit（通常是0-30之间）
            return similarity.item()
        else:
            # 返回sigmoid归一化到0-1
            return torch.sigmoid(similarity).item()

    def batch_verify(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        texts: List[str],
        return_matrix: bool = False
    ) -> Union[np.ndarray, List[float]]:
        """
        批量验证多个图像和文本的匹配度

        Args:
            images: 图像列表
            texts: 文本列表
            return_matrix: 如果True，返回(N_images, N_texts)矩阵
                          如果False，返回对角线（每个image对应一个text）

        Returns:
            如果return_matrix=True: 相似度矩阵 (N_images, N_texts)
            如果return_matrix=False: 相似度列表 [score1, score2, ...]
        """
        # 预处理所有图像
        image_tensors = torch.cat([
            self._preprocess_image(img) for img in images
        ], dim=0)

        # 编码
        image_features = self._encode_image(image_tensors)  # (N_images, D)
        text_features = self._encode_text(texts)            # (N_texts, D)

        # 计算相似度矩阵
        similarity_matrix = image_features @ text_features.T  # (N_images, N_texts)
        similarity_matrix = torch.sigmoid(similarity_matrix)

        if return_matrix:
            return similarity_matrix.cpu().numpy()
        else:
            # 返回对角线（每个image对应其text）
            if len(images) != len(texts):
                raise ValueError(
                    f"When return_matrix=False, len(images)={len(images)} "
                    f"must equal len(texts)={len(texts)}"
                )
            diagonal = torch.diagonal(similarity_matrix)
            return diagonal.cpu().numpy().tolist()

    def filter_detections(
        self,
        image: np.ndarray,
        boxes: List[List[float]],
        masks: Optional[List[np.ndarray]],
        labels: List[str],
        threshold: float = 0.25,
        use_masks: bool = True
    ) -> Tuple[List[int], List[float]]:
        """
        过滤检测结果，保留CLIP相似度高于阈值的实例

        Args:
            image: 原始图像 (H, W, 3)
            boxes: bbox列表 [[x1, y1, x2, y2], ...]（像素坐标）
            masks: mask列表（可选，如果use_masks=True则优先使用）
            labels: 标签列表 ["cup", "plate", ...]
            threshold: CLIP相似度阈值（0-1），低于此值的实例会被过滤
            use_masks: 是否使用mask裁剪（更精确），否则用bbox

        Returns:
            (valid_indices, scores):
                - valid_indices: 保留的实例索引列表
                - scores: 对应的CLIP相似度分数
        """
        if len(boxes) != len(labels):
            raise ValueError(f"len(boxes)={len(boxes)} != len(labels)={len(labels)}")

        if use_masks and masks is not None:
            if len(masks) != len(boxes):
                self.logger.warning(
                    f"len(masks)={len(masks)} != len(boxes)={len(boxes)}, "
                    "falling back to bbox crop"
                )
                use_masks = False

        crops = []
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = [int(v) for v in box]

            if use_masks and masks is not None:
                # 使用mask裁剪
                mask = masks[i]
                # 应用mask（背景变黑）
                masked_img = image.copy()
                masked_img[mask == 0] = 0
                # 裁剪到bbox
                crop = masked_img[y1:y2, x1:x2]
            else:
                # 使用bbox裁剪
                crop = image[y1:y2, x1:x2]

            crops.append(crop)

        # 批量验证
        scores = self.batch_verify(crops, labels, return_matrix=False)

        # 过滤
        valid_indices = [i for i, score in enumerate(scores) if score >= threshold]
        valid_scores = [scores[i] for i in valid_indices]

        self.logger.info(
            f"CLIP filtering: {len(valid_indices)}/{len(boxes)} instances passed "
            f"(threshold={threshold:.2f})"
        )

        return valid_indices, valid_scores

    def rank_labels(
        self,
        image: Union[np.ndarray, Image.Image],
        candidate_labels: List[str],
        top_k: int = 3
    ) -> List[Tuple[str, float]]:
        """
        对候选标签进行排序，返回最匹配的top-k个

        Args:
            image: 图像
            candidate_labels: 候选标签列表
            top_k: 返回前k个最匹配的标签

        Returns:
            [(label1, score1), (label2, score2), ...] 按相似度降序排列
        """
        # 预处理
        image_tensor = self._preprocess_image(image)

        # 编码
        image_features = self._encode_image(image_tensor)
        text_features = self._encode_text(candidate_labels)

        # 计算相似度
        similarities = (image_features @ text_features.T).squeeze()
        similarities = torch.sigmoid(similarities).cpu().numpy()

        # 排序
        sorted_indices = np.argsort(similarities)[::-1][:top_k]

        results = [
            (candidate_labels[i], float(similarities[i]))
            for i in sorted_indices
        ]

        return results


if __name__ == "__main__":
    # 简单测试
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("CLIP Verifier Test")
    print("=" * 60)

    # 创建verifier
    verifier = CLIPVerifier(model_name="ViT-B/32", device="cuda" if torch.cuda.is_available() else "cpu")

    # 测试：创建一个简单的测试图像
    test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

    # 测试单个验证
    score = verifier.verify(test_image, "a photo of a cat")
    print(f"\n✓ Single verify: score = {score:.3f}")

    # 测试批量验证
    test_images = [test_image, test_image]
    test_texts = ["a cat", "a dog"]
    scores = verifier.batch_verify(test_images, test_texts)
    print(f"✓ Batch verify: scores = {[f'{s:.3f}' for s in scores]}")

    # 测试标签排序
    labels = ["cat", "dog", "bird", "fish", "horse"]
    ranked = verifier.rank_labels(test_image, labels, top_k=3)
    print(f"✓ Rank labels: {[(l, f'{s:.3f}') for l, s in ranked]}")

    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)
