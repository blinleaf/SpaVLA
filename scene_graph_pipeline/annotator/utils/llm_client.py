"""
LLM API Client (OpenAI兼容格式)

基于annotate_instruction_api_batch.py中的API调用逻辑封装

Usage:
    from annotator.utils.llm_client import LLMClient, image_to_data_url

    client = LLMClient()  # 使用默认配置

    # 带图像的对话
    img_urls = [image_to_data_url(img) for img in images]
    response = client.chat_with_images(img_urls, prompt_text)

    # 解析JSON响应
    result = client.chat_with_images_json(img_urls, prompt_text)
"""

import io
import os
import re
import json
import base64
import time
import logging
from typing import Optional, List, Dict, Union
from PIL import Image
import numpy as np

from openai import OpenAI

logger = logging.getLogger(__name__)


# 默认API配置
DEFAULT_API_CONFIG = {
    "api_key": os.getenv("OBJECT_API_KEY"),
    "base_url": os.getenv("OBJECT_API_BASE_URL"),
}
DEFAULT_MODEL = os.getenv("OBJECT_MODEL", "")
FALLBACK_MODELS = []


def image_to_data_url(img: Union[Image.Image, np.ndarray], format: str = "webp") -> str:
    """将图像转换为data URL"""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)

    buf = io.BytesIO()
    img.save(buf, format=format)
    mime_type = f"image/{format}"
    return f"data:{mime_type};base64,{base64.b64encode(buf.getvalue()).decode()}"


def clean_json_string(raw: str) -> str:
    """清理JSON响应（移除markdown代码块标记）"""
    return re.sub(r"^```(?:json)?\n?|\n?```$", "", raw.strip())


class LLMClient:
    """LLM API客户端"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        max_retries: int = 5,
        retry_delay: float = 5.0,
        fallback_models: Optional[List[str]] = None
    ):
        """
        初始化LLM客户端

        Args:
            api_key: API密钥（默认使用DEFAULT_API_CONFIG）
            base_url: API基础URL
            model: 模型名称
            max_retries: 最大重试次数
            retry_delay: 初始重试延迟（秒）
            fallback_models: 备选模型列表（主模型失败时依次尝试）
        """
        if not ((api_key or DEFAULT_API_CONFIG["api_key"]) and (base_url or DEFAULT_API_CONFIG["base_url"]) and (model or DEFAULT_MODEL)):
            raise ValueError("Set OBJECT_API_KEY, OBJECT_API_BASE_URL and OBJECT_MODEL")
        self.api_key = api_key or DEFAULT_API_CONFIG["api_key"]
        self.base_url = base_url or DEFAULT_API_CONFIG["base_url"]
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.fallback_models = fallback_models if fallback_models is not None else list(FALLBACK_MODELS)

        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )

        logger.info(f"LLMClient initialized: {self.base_url}, model={self.model}, "
                     f"fallbacks={self.fallback_models}")

    def _build_messages_with_images(
        self,
        img_urls: List[str],
        prompt_text: str,
        image_detail: str = "low"
    ) -> List[Dict]:
        """构建带图像的messages"""
        content = []

        for url in img_urls:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": url,
                    "detail": image_detail
                }
            })

        content.append({
            "type": "text",
            "text": prompt_text
        })

        return [{"role": "user", "content": content}]

    def _call_api(
        self,
        messages: List[Dict],
        model: str,
        max_retries: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        发送单模型请求（含retry）

        Args:
            messages: 消息列表
            model: 模型名称
            max_retries: 最大重试次数（None使用默认值）
            **kwargs: 其他参数

        Returns:
            模型响应文本

        Raises:
            Exception: 所有重试失败后抛出
        """
        retries = max_retries if max_retries is not None else self.max_retries
        retry_count = 0
        wait_time = self.retry_delay

        while retry_count <= retries:
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    stream=False,
                    **kwargs
                )
                return response.choices[0].message.content

            except Exception as e:
                retry_count += 1
                if retry_count > retries:
                    raise

                logger.warning(f"LLM request error [{model}] (attempt {retry_count}/{retries}): {e}")
                logger.info(f"Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
                wait_time *= 2

    def complete(
        self,
        messages: List[Dict],
        model: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        发送请求并获取响应（支持模型级fallback）

        主模型重试失败后，依次尝试 fallback_models（每个模型1次retry）。

        Args:
            messages: 消息列表
            model: 模型名称
            **kwargs: 其他参数

        Returns:
            模型响应文本
        """
        primary = model or self.model
        models_to_try = [primary] + [m for m in self.fallback_models if m != primary]
        last_error = None

        for i, m in enumerate(models_to_try):
            is_primary = (i == 0)
            retries = self.max_retries if is_primary else 1
            try:
                result = self._call_api(messages, model=m, max_retries=retries, **kwargs)
                if not is_primary:
                    logger.warning(f"Primary model '{primary}' failed, succeeded with fallback '{m}'")
                return result
            except Exception as e:
                last_error = e
                if is_primary:
                    logger.warning(f"Primary model '{primary}' failed after {retries} retries: {e}")
                else:
                    logger.warning(f"Fallback model '{m}' failed: {e}")

        logger.error(f"All models failed: {[primary] + self.fallback_models}")
        raise last_error

    def chat(self, text: str, **kwargs) -> str:
        """简单文本对话"""
        messages = [{"role": "user", "content": text}]
        return self.complete(messages, **kwargs)

    def chat_with_images(
        self,
        img_urls: List[str],
        prompt_text: str,
        image_detail: str = "low",
        **kwargs
    ) -> str:
        """
        带图像的对话

        Args:
            img_urls: 图像data URL列表
            prompt_text: 提示文本
            image_detail: 图像细节级别 ("low", "high", "auto")

        Returns:
            模型响应文本
        """
        messages = self._build_messages_with_images(img_urls, prompt_text, image_detail)
        return self.complete(messages, **kwargs)

    def chat_with_images_json(
        self,
        img_urls: List[str],
        prompt_text: str,
        image_detail: str = "low",
        **kwargs
    ) -> Dict:
        """
        带图像的对话，期望JSON响应

        Returns:
            解析后的JSON字典
        """
        response = self.chat_with_images(img_urls, prompt_text, image_detail, **kwargs)
        cleaned = clean_json_string(response)
        return json.loads(cleaned)

    def identify_objects(
        self,
        image: Union[Image.Image, np.ndarray],
        custom_prompt: Optional[str] = None
    ) -> List[str]:
        """
        识别图像中的物体

        Args:
            image: 输入图像
            custom_prompt: 自定义提示

        Returns:
            物体名称列表
        """
        prompt = custom_prompt or """List all distinct objects visible in this image.
Return ONLY a JSON array of object names, like: ["cup", "table", "apple"]
Do not include background elements like wall, floor, or ceiling.
Do not include the robot itself."""

        img_url = image_to_data_url(image)
        response = self.chat_with_images([img_url], prompt)
        cleaned = clean_json_string(response)

        try:
            objects = json.loads(cleaned)
            if isinstance(objects, list):
                return [str(obj) for obj in objects]
        except json.JSONDecodeError:
            pass

        # 尝试从文本中提取
        return [obj.strip() for obj in response.replace('[', '').replace(']', '').replace('"', '').split(',')]

    def generate_grounding_prompt(
        self,
        image: Union[Image.Image, np.ndarray],
        filter_background: bool = True
    ) -> str:
        """
        为Grounding DINO生成物体检测prompt

        Args:
            image: 输入图像
            filter_background: 是否过滤背景物体

        Returns:
            格式化的prompt，如 "cup . table . apple ."
        """
        objects = self.identify_objects(image)

        if filter_background:
            background_words = {
                'wall', 'floor', 'ceiling', 'background', 'sky',
                'ground', 'surface', 'room', 'space', 'table top'
            }
            objects = [obj for obj in objects
                      if obj.lower() not in background_words]

        return " . ".join(objects) + " ."


# 便捷函数
def create_llm_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: str = DEFAULT_MODEL
) -> LLMClient:
    """创建LLM客户端"""
    return LLMClient(api_key=api_key, base_url=base_url, model=model)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='LLM Client Test')
    parser.add_argument('--image', type=str, help='Image path for vision test')
    args = parser.parse_args()

    # 创建客户端
    client = LLMClient()

    # 测试文本对话
    print("Testing text chat...")
    response = client.chat("Hello! What's 2+2?")
    print(f"Response: {response}\n")

    # 测试图像对话
    if args.image:
        print("Testing vision chat...")
        image = Image.open(args.image).convert('RGB')

        objects = client.identify_objects(image)
        print(f"Objects: {objects}\n")

        prompt = client.generate_grounding_prompt(image)
        print(f"Grounding prompt: {prompt}\n")
