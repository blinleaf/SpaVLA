"""
Object Identifier - 使用LLM识别图像中的物体

功能：
- 识别图像中所有可见物体
- 排除机器人/EEF/gripper相关物体
- 返回用于Grounding DINO的物体列表

Usage:
    from annotator.pipeline.scene_graph import ObjectIdentifier

    identifier = ObjectIdentifier()
    objects = identifier.identify(image)
    # ['cup', 'apple', 'table', ...]

    grounding_prompt = identifier.get_grounding_prompt(image)
    # "cup . apple . table ."
"""

import logging
import json
import re
from typing import List, Optional, Dict, Union
from PIL import Image
import numpy as np

from annotator.utils.llm_client import LLMClient, image_to_data_url, clean_json_string

logger = logging.getLogger(__name__)


# 需要排除的物体关键词（机器人相关）
EXCLUDED_KEYWORDS = {
    # 机器人部件
    'robot', 'gripper', 'arm', 'end effector', 'end-effector', 'eef',
    'manipulator', 'robotic', 'claw', 'finger', 'hand', 'wrist',
    # 背景元素
    'wall', 'floor', 'ceiling', 'background', 'shadow',
}

SUPPORT_TYPES = [
    "freestanding_rigid",
    "hollow_container",
    "support_surface",
    "deformable",
    "unknown"
]


class ObjectIdentifier:
    """使用LLM识别图像中的物体"""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        exclude_keywords: Optional[set] = None
    ):
        """
        初始化物体识别器

        Args:
            llm_client: LLM客户端（默认使用默认配置创建）
            exclude_keywords: 需要排除的关键词集合
        """
        self.llm = llm_client or LLMClient()
        self.exclude_keywords = exclude_keywords or EXCLUDED_KEYWORDS

    def identify(
        self,
        image: Union[Image.Image, np.ndarray],
        include_attributes: bool = False
    ) -> List[str]:
        """
        识别图像中的物体

        Args:
            image: 输入图像
            include_attributes: 是否包含物体属性（颜色、大小等）

        Returns:
            物体名称列表，如 ['cup', 'apple', 'table']
        """
        if include_attributes:
            prompt = self._build_attribute_prompt()
        else:
            prompt = self._build_simple_prompt()

        img_url = image_to_data_url(image)
        response = self.llm.chat_with_images([img_url], prompt)

        objects = self._parse_response(response)
        filtered = self._filter_objects(objects)

        logger.info(f"Identified {len(filtered)} objects: {filtered}")
        return filtered

    def identify_with_details(
        self,
        image: Union[Image.Image, np.ndarray]
    ) -> List[Dict]:
        """
        识别物体并返回详细信息

        Returns:
            物体信息列表，如 [{'name': 'cup', 'color': 'red', 'attributes': ['plastic']}]
        """
        prompt = """Identify all distinct objects in this image.

For each object, provide:
- name: the object name (e.g., "cup", "apple")
- color: the dominant color (if applicable)
- attributes: list of other notable attributes

Exclude:
- The robot arm, gripper, or any robot parts
- Background elements (wall, floor, ceiling)

Return ONLY a JSON array, like:
[
    {"name": "cup", "color": "red", "attributes": ["plastic", "small"]},
    {"name": "apple", "color": "green", "attributes": ["fresh"]}
]"""

        img_url = image_to_data_url(image)
        response = self.llm.chat_with_images([img_url], prompt)

        try:
            cleaned = clean_json_string(response)
            objects = json.loads(cleaned)
            if isinstance(objects, list):
                # 过滤排除项
                return [
                    obj for obj in objects
                    if isinstance(obj, dict)
                    and not self._should_exclude(obj.get('name', ''))
                ]
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse detailed response: {response}")

        return []

    def identify_with_type(
        self,
        image: Union[Image.Image, np.ndarray]
    ) -> List[Dict]:
        """
        识别物体并返回名称 + support_type

        Returns:
            物体信息列表，如 [{'name': 'cup', 'type': 'freestanding_rigid'}, ...]
        """
        prompt = """Identify all distinct objects in this image.

For each object, provide:
- name: the object name (e.g., "cup", "apple")
- type: classify as one of:
  - freestanding_rigid (cup, box, fruit, block, bottle)
  - hollow_container (pot, bowl, colander, sink basin)
  - support_surface (table, countertop, stovetop, cutting board)
  - deformable (cloth, towel, rope)
  - unknown

Exclude: robot arm, gripper, robot parts, wall, floor, ceiling, background.

Return ONLY a JSON array, like:
[{"name": "cup", "type": "freestanding_rigid"}, {"name": "table", "type": "support_surface"}]"""

        img_url = image_to_data_url(image)
        response = self.llm.chat_with_images([img_url], prompt)

        try:
            cleaned = clean_json_string(response)
            objects = json.loads(cleaned)
            if isinstance(objects, list):
                result = []
                for obj in objects:
                    if isinstance(obj, dict) and not self._should_exclude(obj.get('name', '')):
                        # Validate type
                        obj_type = obj.get('type', 'unknown')
                        if obj_type not in SUPPORT_TYPES:
                            obj_type = 'unknown'
                        result.append({
                            'name': obj.get('name', ''),
                            'type': obj_type
                        })
                logger.info(f"Identified {len(result)} objects with types: {result}")
                return result
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse typed response: {response}")

        return []

    def get_grounding_prompt_with_types(
        self,
        image: Union[Image.Image, np.ndarray]
    ) -> tuple:
        """
        获取 Grounding DINO prompt + type map

        Returns:
            (prompt_str, type_map) where type_map = {name: type}
        """
        objects = self.identify_with_type(image)
        names = [obj['name'] for obj in objects]
        type_map = {obj['name']: obj['type'] for obj in objects}
        prompt_str = " . ".join(names) + " ." if names else ""
        return prompt_str, type_map

    def get_grounding_prompt(
        self,
        image: Union[Image.Image, np.ndarray],
        include_attributes: bool = False
    ) -> str:
        """
        获取用于Grounding DINO的prompt

        Args:
            image: 输入图像
            include_attributes: 是否在prompt中包含属性

        Returns:
            格式化的prompt，如 "cup . apple . table ."
        """
        if include_attributes:
            objects = self.identify_with_details(image)
            # 构建带属性的prompt
            prompts = []
            for obj in objects:
                name = obj.get('name', '')
                color = obj.get('color', '')
                if color and color != 'unknown':
                    prompts.append(f"{color} {name}")
                else:
                    prompts.append(name)
            return " . ".join(prompts) + " ."
        else:
            objects = self.identify(image)
            return " . ".join(objects) + " ."

    def _build_simple_prompt(self) -> str:
        """构建简单识别prompt"""
        return """List all distinct objects visible in this image.

Rules:
- Return ONLY object names, no descriptions
- Do NOT include robot arm, gripper, or any robot parts
- Do NOT include background elements (wall, floor, ceiling)
- Be specific (use "coffee cup" instead of just "cup" if identifiable)

Return ONLY a JSON array of object names, like:
["coffee cup", "apple", "wooden table", "keyboard"]"""

    def _build_attribute_prompt(self) -> str:
        """构建带属性的识别prompt"""
        return """List all distinct objects visible in this image, including their key attributes.

Rules:
- Include color when clearly visible
- Include size (small/medium/large) when relevant
- Do NOT include robot arm, gripper, or any robot parts
- Do NOT include background elements (wall, floor, ceiling)

Return ONLY a JSON array, like:
["red apple", "small blue cup", "wooden table"]"""

    def _parse_response(self, response: str) -> List[str]:
        """解析LLM响应"""
        cleaned = clean_json_string(response)

        try:
            objects = json.loads(cleaned)
            if isinstance(objects, list):
                return [str(obj).strip() for obj in objects if obj]
        except json.JSONDecodeError:
            pass

        # 尝试从文本中提取
        # 处理可能的列表格式
        text = response.replace('[', '').replace(']', '').replace('"', '').replace("'", "")
        objects = [obj.strip() for obj in text.split(',') if obj.strip()]
        return objects

    def _filter_objects(self, objects: List[str]) -> List[str]:
        """过滤排除项"""
        return [obj for obj in objects if not self._should_exclude(obj)]

    def _should_exclude(self, obj_name: str) -> bool:
        """检查是否应该排除该物体"""
        obj_lower = obj_name.lower()
        for keyword in self.exclude_keywords:
            if keyword in obj_lower:
                return True
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Object Identifier Test')
    parser.add_argument('--image', type=str, required=True, help='Image path')
    args = parser.parse_args()

    # 测试
    identifier = ObjectIdentifier()
    image = Image.open(args.image).convert('RGB')

    print("=== Simple Identification ===")
    objects = identifier.identify(image)
    print(f"Objects: {objects}")

    print("\n=== Detailed Identification ===")
    details = identifier.identify_with_details(image)
    for obj in details:
        print(f"  - {obj}")

    print("\n=== Grounding Prompt ===")
    prompt = identifier.get_grounding_prompt(image)
    print(f"Prompt: {prompt}")
