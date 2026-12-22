"""
RLDS Dataset Loader for Robot Manipulation Datasets

Based on TensorFlow Datasets (RLDS format), simplified for data loading and inspection.
Inspired by openvla-oft but focused on loading rather than training.

Usage:
    from datasets.rlds import RLDSDatasetLoader

    loader = RLDSDatasetLoader(
        dataset_name="droid",
        data_dir="data/OXE_RLDS",
        split="train"
    )

    # Iterate through episodes
    for episode in loader.as_dataset().take(10):
        for step in episode['steps']:
            image = step['observation']['image']
            action = step['action']
"""

import json
import tensorflow as tf
import tensorflow_datasets as tfds
from pathlib import Path
from typing import Dict, Optional, Iterator, Any, List
import numpy as np
from PIL import Image

# Disable GPU for TensorFlow (won't conflict with PyTorch)
tf.config.set_visible_devices([], 'GPU')


class RLDSLoader:
    """
    RLDS Format Dataset Loader

    Loads datasets in RLDS (Robot Learning Dataset Standard) format,
    which uses TensorFlow Datasets under the hood.
    """

    def __init__(
        self,
        dataset_name: str,
        data_dir: str,
        split: str = "train",
        shuffle: bool = False,
        verbose: bool = True
    ):
        """
        Args:
            dataset_name: Name of the RLDS dataset (e.g., "droid", "bridge")
            data_dir: Root directory containing RLDS datasets
            split: Dataset split ("train", "val", etc.)
            shuffle: Whether to shuffle episodes
            verbose: Print loading information
        """
        self.dataset_name = dataset_name
        self.data_dir = Path(data_dir)
        self.split = split
        self.shuffle = shuffle
        self.verbose = verbose

        self.dataset = None
        self.info = None
        self.builder = None

    def load(self) -> 'RLDSLoader':
        """Load the RLDS dataset"""
        if self.verbose:
            print(f"[INFO] Loading RLDS dataset: {self.dataset_name}")
            print(f"[INFO] Data directory: {self.data_dir}")

        try:
            # Load dataset builder
            self.builder = tfds.builder(
                self.dataset_name,
                data_dir=str(self.data_dir)
            )

            # Load dataset
            self.dataset = self.builder.as_dataset(
                split=self.split,
                shuffle_files=self.shuffle
            )

            # Get dataset info
            self.info = self.builder.info

            if self.verbose:
                print(f"[OK] Dataset loaded successfully!")
                print(f"  Name: {self.info.name}")
                print(f"  Version: {self.info.version}")
                if hasattr(self.info, 'splits'):
                    for split_name, split_info in self.info.splits.items():
                        print(f"  Split '{split_name}': {split_info.num_examples} episodes")

            return self

        except Exception as e:
            print(f"[ERROR] Failed to load RLDS dataset: {e}")
            raise

    def as_dataset(self) -> tf.data.Dataset:
        """Get the underlying TensorFlow Dataset"""
        if self.dataset is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        return self.dataset

    def get_episode(self, episode_idx: int) -> Dict:
        """
        Get a specific episode by index

        Args:
            episode_idx: Episode index

        Returns:
            Episode dictionary with 'steps' key
        """
        if self.dataset is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")

        # Skip to the desired episode
        episode = self.dataset.skip(episode_idx).take(1)

        for ep in episode:
            return {k: v.numpy() if hasattr(v, 'numpy') else v for k, v in ep.items()}

        raise IndexError(f"Episode {episode_idx} not found")

    def iter_episodes(self, num_episodes: Optional[int] = None) -> Iterator[Dict]:
        """
        Iterate through episodes

        Args:
            num_episodes: Maximum number of episodes to iterate (None for all)

        Yields:
            Episode dictionaries
        """
        if self.dataset is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")

        dataset = self.dataset if num_episodes is None else self.dataset.take(num_episodes)

        for episode in dataset:
            yield self._convert_episode(episode)

    def iter_episode_steps(
        self,
        episode_idx: int,
        image_keys: Optional[List[str]] = None
    ) -> Iterator[Dict]:
        """
        Iterate through steps in a specific episode

        Args:
            episode_idx: Episode index
            image_keys: List of image observation keys to extract (None for all)

        Yields:
            Step dictionaries with keys: 'observation', 'action', 'reward', etc.
        """
        episode = self.get_episode(episode_idx)

        if 'steps' not in episode:
            raise ValueError(f"Episode does not contain 'steps' key")

        steps = episode['steps']
        num_steps = len(steps['action']) if isinstance(steps, dict) and 'action' in steps else 0

        for step_idx in range(num_steps):
            step_data = {}

            # Extract each field for this step
            for key, value in steps.items():
                if isinstance(value, (np.ndarray, list)):
                    step_data[key] = value[step_idx]
                else:
                    step_data[key] = value

            # Extract images if specified
            if image_keys and 'observation' in step_data:
                obs = step_data['observation']
                if isinstance(obs, dict):
                    images = {}
                    for img_key in image_keys:
                        if img_key in obs:
                            img_data = obs[img_key]
                            if isinstance(img_data, bytes):
                                # Decode image
                                images[img_key] = tf.image.decode_image(img_data).numpy()
                            else:
                                images[img_key] = img_data
                    step_data['images'] = images

            yield step_data

    def _convert_episode(self, episode: tf.data.Dataset) -> Dict:
        """Convert TensorFlow episode to numpy/python types"""
        result = {}
        for key, value in episode.items():
            if hasattr(value, 'numpy'):
                result[key] = value.numpy()
            elif isinstance(value, dict):
                result[key] = self._convert_episode(value)
            elif isinstance(value, tf.data.Dataset):
                # For nested datasets (like 'steps'), convert to list
                result[key] = list(value.as_numpy_iterator())
            else:
                result[key] = value
        return result

    def get_dataset_info(self) -> Dict[str, Any]:
        """Get dataset metadata"""
        if self.info is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")

        info_dict = {
            'name': self.info.name,
            'version': str(self.info.version),
            'description': self.info.description,
        }

        if hasattr(self.info, 'splits'):
            info_dict['splits'] = {
                name: {'num_examples': split_info.num_examples}
                for name, split_info in self.info.splits.items()
            }

        if hasattr(self.info, 'features'):
            info_dict['features'] = str(self.info.features)

        return info_dict

    def print_episode_structure(self, episode_idx: int = 0):
        """Print the structure of an episode for inspection"""
        episode = self.get_episode(episode_idx)

        print(f"\n{'='*70}")
        print(f"Episode {episode_idx} Structure")
        print('='*70)

        def print_structure(data, indent=0):
            prefix = "  " * indent
            if isinstance(data, dict):
                for key, value in data.items():
                    if isinstance(value, dict):
                        print(f"{prefix}{key}: dict")
                        print_structure(value, indent + 1)
                    elif isinstance(value, (np.ndarray, list)):
                        shape = value.shape if isinstance(value, np.ndarray) else len(value)
                        dtype = value.dtype if isinstance(value, np.ndarray) else type(value[0]) if value else None
                        print(f"{prefix}{key}: shape={shape}, dtype={dtype}")
                    else:
                        print(f"{prefix}{key}: {type(value).__name__}")
            else:
                print(f"{prefix}shape={data.shape if hasattr(data, 'shape') else len(data)}")

        print_structure(episode)
        print('='*70 + '\n')


# Convenience function
def load_rlds_dataset(
    dataset_name: str,
    data_dir: str,
    split: str = "train",
    **kwargs
) -> RLDSLoader:
    """
    Convenience function to load an RLDS dataset

    Args:
        dataset_name: Name of dataset
        data_dir: Data directory
        split: Split name
        **kwargs: Additional arguments for RLDSLoader

    Returns:
        Loaded RLDSLoader instance
    """
    loader = RLDSLoader(dataset_name, data_dir, split, **kwargs)
    loader.load()
    return loader
