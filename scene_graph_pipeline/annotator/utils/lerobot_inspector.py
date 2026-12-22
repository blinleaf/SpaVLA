"""
LeRobot Dataset Inspector
用于探索和分析 LeRobot 格式的数据集结构

支持两种加载方式：
1. 使用 lerobot 库（如果本地存在 utils/lerobot/）
2. 使用 HuggingFace datasets 库（fallback）

Note: lerobot 库本身不提交到 git，但代码支持使用它。
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
import numpy as np

# 尝试导入 lerobot 库（如果本地存在）
LEROBOT_PATH = Path(__file__).parent / "lerobot"
LEROBOT_AVAILABLE = False

if LEROBOT_PATH.exists():
    sys.path.insert(0, str(LEROBOT_PATH))
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        LEROBOT_AVAILABLE = True
        print("[INFO] lerobot library found and loaded from utils/lerobot/")
    except ImportError as e:
        print(f"[WARN] lerobot found but failed to import: {e}")
        LEROBOT_AVAILABLE = False

# Fallback to HuggingFace datasets
try:
    from datasets import load_dataset, load_from_disk
    HF_DATASETS_AVAILABLE = True
except ImportError:
    HF_DATASETS_AVAILABLE = False
    print("[WARN] HuggingFace datasets not available. Install with: pip install datasets")

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("[WARN] pandas not available. Install with: pip install pandas")

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


class LeRobotDatasetInspector:
    """
    LeRobot 数据集检查器

    用法:
        inspector = LeRobotDatasetInspector("/path/to/lerobot_bridge_dataset")
        inspector.survey()
        inspector.print_summary()
    """

    def __init__(self, dataset_path: str):
        """
        初始化检查器

        Args:
            dataset_path: LeRobot 数据集路径（可以是本地路径或 HuggingFace repo ID）
        """
        self.dataset_path = dataset_path
        self.dataset = None
        self.metadata = {}
        self.structure_info = {}

    def load_dataset(self, split: str = "train") -> bool:
        """
        加载数据集
        优先使用 lerobot 库，fallback 到 HuggingFace datasets
        """
        # 方法1: 尝试使用 lerobot 库
        if LEROBOT_AVAILABLE:
            try:
                print(f"[INFO] Loading dataset with lerobot: {self.dataset_path}")
                self.dataset = LeRobotDataset(self.dataset_path)
                print(f"[OK] Dataset loaded with lerobot! ({len(self.dataset)} samples)")
                return True
            except Exception as e:
                print(f"[WARN] lerobot failed: {e}")
                print(f"[INFO] Falling back to HuggingFace datasets...")

        # 方法2: Fallback to HuggingFace datasets
        if not HF_DATASETS_AVAILABLE:
            print("[ERROR] Neither lerobot nor HuggingFace datasets is available.")
            print("[INFO] Please:")
            print("  1. Clone lerobot to utils/: git clone https://github.com/huggingface/lerobot.git")
            print("  2. Or install datasets: pip install datasets")
            return False

        try:
            # 尝试从本地加载
            if os.path.exists(self.dataset_path):
                print(f"[INFO] Loading dataset from local path: {self.dataset_path}")
                self.dataset = load_from_disk(self.dataset_path)
            else:
                # 尝试从 HuggingFace Hub 加载
                print(f"[INFO] Loading dataset from HuggingFace Hub: {self.dataset_path}")
                self.dataset = load_dataset(self.dataset_path, split=split)

            print(f"[OK] Dataset loaded with HuggingFace datasets!")
            return True

        except Exception as e:
            print(f"[ERROR] Failed to load dataset: {e}")
            return False

    def survey(self) -> Dict[str, Any]:
        """
        全面调查数据集结构

        Returns:
            包含数据集结构信息的字典
        """
        if self.dataset is None:
            if not self.load_dataset():
                return {}

        print("\n" + "="*60)
        print("LeRobot Dataset Structure Survey")
        print("="*60)

        # 1. 基本信息
        self._survey_basic_info()

        # 2. 数据结构
        self._survey_schema()

        # 3. Episode 结构
        self._survey_episodes()

        # 4. 图像数据
        self._survey_images()

        # 5. 动作和状态
        self._survey_actions_and_states()

        # 6. 语言指令
        self._survey_language()

        return self.structure_info

    def _survey_basic_info(self):
        """调查基本信息"""
        print("\n[1] Basic Information")
        print("-" * 60)

        num_samples = len(self.dataset)
        features = self.dataset.features

        info = {
            'num_samples': num_samples,
            'features': list(features.keys()),
            'feature_types': {k: str(v) for k, v in features.items()}
        }

        print(f"  Total samples: {num_samples:,}")
        print(f"  Features: {list(features.keys())}")

        self.structure_info['basic'] = info

    def _survey_schema(self):
        """调查数据模式"""
        print("\n[2] Data Schema")
        print("-" * 60)

        features = self.dataset.features
        schema = {}

        for key, feature_type in features.items():
            schema[key] = {
                'type': str(feature_type),
                'dtype': getattr(feature_type, 'dtype', None),
                'shape': getattr(feature_type, 'shape', None)
            }

            print(f"  {key}:")
            print(f"    Type: {feature_type}")

            # 尝试获取第一个样本的实际形状
            if len(self.dataset) > 0:
                try:
                    sample_value = self.dataset[0][key]
                    if isinstance(sample_value, (np.ndarray, list)):
                        actual_shape = np.array(sample_value).shape
                        schema[key]['actual_shape'] = actual_shape
                        print(f"    Actual shape: {actual_shape}")
                    elif isinstance(sample_value, str):
                        print(f"    Example: '{sample_value[:50]}...'")
                    else:
                        print(f"    Example value: {sample_value}")
                except Exception as e:
                    print(f"    (Could not read sample: {e})")

        self.structure_info['schema'] = schema

    def _survey_episodes(self):
        """调查 episode 结构"""
        print("\n[3] Episode Structure")
        print("-" * 60)

        # LeRobot 数据集通常有 episode_index 字段
        if 'episode_index' in self.dataset.features:
            episode_indices = np.array(self.dataset['episode_index'])
            unique_episodes = np.unique(episode_indices)

            # 统计每个 episode 的长度
            episode_lengths = []
            for ep_idx in unique_episodes[:min(100, len(unique_episodes))]:  # 采样前100个
                length = np.sum(episode_indices == ep_idx)
                episode_lengths.append(length)

            episode_info = {
                'has_episodes': True,
                'num_episodes': len(unique_episodes),
                'avg_episode_length': np.mean(episode_lengths),
                'min_episode_length': np.min(episode_lengths),
                'max_episode_length': np.max(episode_lengths),
                'episode_length_std': np.std(episode_lengths)
            }

            print(f"  Number of episodes: {len(unique_episodes):,}")
            print(f"  Average episode length: {np.mean(episode_lengths):.1f} steps")
            print(f"  Episode length range: [{np.min(episode_lengths)}, {np.max(episode_lengths)}]")
            print(f"  Episode length std: {np.std(episode_lengths):.1f}")

        else:
            episode_info = {'has_episodes': False}
            print("  [INFO] No episode_index field found")

        self.structure_info['episodes'] = episode_info

    def _survey_images(self):
        """调查图像数据"""
        print("\n[4] Image Data")
        print("-" * 60)

        # 查找所有图像字段（通常以 'image' 开头或包含 'observation'）
        image_fields = []
        for key in self.dataset.features.keys():
            if 'image' in key.lower() or 'observation' in key.lower():
                # 检查是否是图像类型
                try:
                    sample = self.dataset[0][key]
                    if isinstance(sample, dict) and 'bytes' in sample:
                        # LeRobot 图像格式: {'bytes': ..., 'path': ...}
                        image_fields.append(key)
                    elif isinstance(sample, (np.ndarray, list)):
                        # 数组格式
                        shape = np.array(sample).shape
                        if len(shape) >= 2:  # 至少是2D
                            image_fields.append(key)
                except:
                    pass

        image_info = {'image_fields': image_fields}

        if image_fields:
            print(f"  Found {len(image_fields)} image field(s): {image_fields}")

            # 分析第一个图像字段
            for img_field in image_fields[:3]:  # 最多显示3个
                try:
                    sample_img = self.dataset[0][img_field]

                    if isinstance(sample_img, dict):
                        print(f"\n  {img_field}:")
                        print(f"    Format: Dictionary (LeRobot format)")
                        print(f"    Keys: {list(sample_img.keys())}")
                        if 'path' in sample_img:
                            print(f"    Path example: {sample_img['path']}")
                    else:
                        img_array = np.array(sample_img)
                        print(f"\n  {img_field}:")
                        print(f"    Shape: {img_array.shape}")
                        print(f"    Dtype: {img_array.dtype}")
                        print(f"    Value range: [{img_array.min()}, {img_array.max()}]")

                        image_info[img_field] = {
                            'shape': img_array.shape,
                            'dtype': str(img_array.dtype)
                        }
                except Exception as e:
                    print(f"  {img_field}: Error reading - {e}")
        else:
            print("  [WARN] No image fields detected")

        self.structure_info['images'] = image_info

    def _survey_actions_and_states(self):
        """调查动作和状态数据"""
        print("\n[5] Actions and States")
        print("-" * 60)

        action_fields = [k for k in self.dataset.features.keys() if 'action' in k.lower()]
        state_fields = [k for k in self.dataset.features.keys() if 'state' in k.lower() or 'qpos' in k.lower()]

        info = {
            'action_fields': action_fields,
            'state_fields': state_fields
        }

        if action_fields:
            print(f"  Action fields: {action_fields}")
            for field in action_fields[:2]:
                try:
                    sample = self.dataset[0][field]
                    if isinstance(sample, (list, np.ndarray)):
                        arr = np.array(sample)
                        print(f"    {field}: shape={arr.shape}, dtype={arr.dtype}")
                        info[field] = {'shape': arr.shape, 'dtype': str(arr.dtype)}
                except Exception as e:
                    print(f"    {field}: Error - {e}")

        if state_fields:
            print(f"  State fields: {state_fields}")
            for field in state_fields[:2]:
                try:
                    sample = self.dataset[0][field]
                    if isinstance(sample, (list, np.ndarray)):
                        arr = np.array(sample)
                        print(f"    {field}: shape={arr.shape}, dtype={arr.dtype}")
                        info[field] = {'shape': arr.shape, 'dtype': str(arr.dtype)}
                except Exception as e:
                    print(f"    {field}: Error - {e}")

        self.structure_info['actions_states'] = info

    def _survey_language(self):
        """调查语言指令数据"""
        print("\n[6] Language Instructions")
        print("-" * 60)

        language_fields = [k for k in self.dataset.features.keys()
                          if any(x in k.lower() for x in ['language', 'instruction', 'text', 'task'])]

        info = {'language_fields': language_fields}

        if language_fields:
            print(f"  Language fields: {language_fields}")

            for field in language_fields:
                try:
                    # 统计唯一指令数
                    instructions = [self.dataset[i][field] for i in range(min(1000, len(self.dataset)))]
                    unique_instructions = set(instructions)

                    print(f"\n  {field}:")
                    print(f"    Total sampled: {len(instructions)}")
                    print(f"    Unique: {len(unique_instructions)}")
                    print(f"    Examples:")
                    for inst in list(unique_instructions)[:3]:
                        print(f"      - {inst}")

                    info[field] = {
                        'num_unique': len(unique_instructions),
                        'examples': list(unique_instructions)[:5]
                    }
                except Exception as e:
                    print(f"  {field}: Error - {e}")
        else:
            print("  [WARN] No language fields detected")

        self.structure_info['language'] = info

    def print_summary(self):
        """打印摘要信息"""
        print("\n" + "="*60)
        print("Summary")
        print("="*60)

        if 'basic' in self.structure_info:
            basic = self.structure_info['basic']
            print(f"Total samples: {basic['num_samples']:,}")

        if 'episodes' in self.structure_info and self.structure_info['episodes'].get('has_episodes'):
            ep = self.structure_info['episodes']
            print(f"Episodes: {ep['num_episodes']:,} episodes")
            print(f"Avg episode length: {ep['avg_episode_length']:.1f} steps")

        if 'images' in self.structure_info:
            img = self.structure_info['images']
            print(f"Image fields: {len(img.get('image_fields', []))}")

        if 'language' in self.structure_info:
            lang = self.structure_info['language']
            print(f"Language fields: {len(lang.get('language_fields', []))}")

    def export_report(self, output_path: str):
        """导出详细报告到JSON文件"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.structure_info, f, indent=2, default=str)

        print(f"\n[OK] Report exported to: {output_path}")

    def get_episode_data(self, episode_index: int) -> Dict[str, Any]:
        """
        获取指定 episode 的所有数据

        Args:
            episode_index: Episode 索引

        Returns:
            Episode 数据字典
        """
        if self.dataset is None:
            raise ValueError("Dataset not loaded")

        if 'episode_index' not in self.dataset.features:
            raise ValueError("Dataset does not have episode_index field")

        # 筛选该 episode 的所有 timesteps
        episode_mask = np.array(self.dataset['episode_index']) == episode_index
        episode_indices = np.where(episode_mask)[0]

        if len(episode_indices) == 0:
            raise ValueError(f"Episode {episode_index} not found")

        # 提取数据
        episode_data = {}
        for key in self.dataset.features.keys():
            episode_data[key] = [self.dataset[int(idx)][key] for idx in episode_indices]

        return episode_data


# ========== 便捷函数 ==========

def survey_lerobot_dataset(dataset_path: str, output_report: Optional[str] = None) -> Dict[str, Any]:
    """
    快速调查 LeRobot 数据集结构

    Args:
        dataset_path: 数据集路径或 HuggingFace repo ID
        output_report: 可选，导出报告路径

    Returns:
        数据集结构信息字典
    """
    inspector = LeRobotDatasetInspector(dataset_path)
    structure_info = inspector.survey()
    inspector.print_summary()

    if output_report:
        inspector.export_report(output_report)

    return structure_info


def visualize_episode_structure(dataset_path: str, episode_index: int = 0):
    """
    可视化单个 episode 的结构

    Args:
        dataset_path: 数据集路径
        episode_index: Episode 索引
    """
    inspector = LeRobotDatasetInspector(dataset_path)
    inspector.load_dataset()

    episode_data = inspector.get_episode_data(episode_index)

    print(f"\n{'='*60}")
    print(f"Episode {episode_index} Structure")
    print(f"{'='*60}")

    print(f"Length: {len(episode_data[list(episode_data.keys())[0]])} steps")

    for key, values in episode_data.items():
        if isinstance(values[0], (list, np.ndarray)):
            arr = np.array(values[0])
            print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")
        elif isinstance(values[0], str):
            print(f"  {key}: '{values[0]}'")
        else:
            print(f"  {key}: {type(values[0])}")


def export_dataset_report(dataset_path: str, output_dir: str):
    """
    导出完整的数据集报告（包括 JSON 和可视化）

    Args:
        dataset_path: 数据集路径
        output_dir: 输出目录
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 生成报告
    structure_info = survey_lerobot_dataset(
        dataset_path,
        output_report=str(output_dir / "dataset_structure.json")
    )

    # 保存摘要文本
    summary_path = output_dir / "dataset_summary.txt"
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("LeRobot Dataset Report\n")
        f.write("="*60 + "\n\n")

        if 'basic' in structure_info:
            f.write("Basic Information:\n")
            f.write(f"  Total samples: {structure_info['basic']['num_samples']:,}\n")
            f.write(f"  Features: {', '.join(structure_info['basic']['features'])}\n\n")

        if 'episodes' in structure_info and structure_info['episodes'].get('has_episodes'):
            ep = structure_info['episodes']
            f.write("Episodes:\n")
            f.write(f"  Number of episodes: {ep['num_episodes']:,}\n")
            f.write(f"  Average length: {ep['avg_episode_length']:.1f} steps\n")
            f.write(f"  Length range: [{ep['min_episode_length']}, {ep['max_episode_length']}]\n\n")

        if 'images' in structure_info:
            img = structure_info['images']
            f.write("Images:\n")
            f.write(f"  Image fields: {', '.join(img.get('image_fields', []))}\n\n")

        if 'language' in structure_info:
            lang = structure_info['language']
            f.write("Language:\n")
            f.write(f"  Language fields: {', '.join(lang.get('language_fields', []))}\n")
            for field in lang.get('language_fields', []):
                if field in lang and 'examples' in lang[field]:
                    f.write(f"\n  {field} examples:\n")
                    for ex in lang[field]['examples'][:5]:
                        f.write(f"    - {ex}\n")

    print(f"\n[OK] Full report exported to: {output_dir}")


# ========== CLI 入口 ==========

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect LeRobot dataset structure")
    parser.add_argument("dataset_path", help="Path to LeRobot dataset or HuggingFace repo ID")
    parser.add_argument("--output", "-o", help="Output report directory", default=None)
    parser.add_argument("--episode", "-e", type=int, help="Visualize specific episode", default=None)

    args = parser.parse_args()

    if args.episode is not None:
        visualize_episode_structure(args.dataset_path, args.episode)
    elif args.output:
        export_dataset_report(args.dataset_path, args.output)
    else:
        survey_lerobot_dataset(args.dataset_path)
