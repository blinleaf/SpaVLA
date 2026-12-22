"""
Multi-view consistent depth estimation.

Wraps DA3's multi-view endpoint to produce temporally consistent depth maps
across multiple camera views or frames.

Usage:
    estimator = MultiViewDepthEstimator(depth_client)
    result = estimator.estimate_consistent_depth(images, intrinsics, extrinsics)
"""

import logging
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
from PIL import Image

from annotator.utils.depth_client import DepthClient

logger = logging.getLogger(__name__)


@dataclass
class MultiViewDepthResult:
    """Result from multi-view depth estimation."""
    depths: List[np.ndarray]  # (N, H, W) per-frame depth
    confidences: List[np.ndarray]  # (N, H, W) per-frame confidence
    is_metric: bool = True


class MultiViewDepthEstimator:
    """Multi-view consistent depth estimation using DA3."""

    def __init__(
        self,
        depth_client: DepthClient,
        logger: Optional[logging.Logger] = None,
    ):
        self.depth_client = depth_client
        self.logger = logger or logging.getLogger(__name__)

    def estimate_consistent_depth(
        self,
        images: List[Image.Image],
        intrinsics: List[np.ndarray],
        extrinsics: List[np.ndarray],
    ) -> MultiViewDepthResult:
        """
        Estimate multi-view consistent depth maps.

        Args:
            images: list of PIL Images
            intrinsics: list of (3, 3) K matrices
            extrinsics: list of (4, 4) cam2world transforms

        Returns:
            MultiViewDepthResult
        """
        self.logger.info(
            f"Multi-view depth estimation: {len(images)} views"
        )

        result = self.depth_client.infer_multi_view(
            images=images,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
        )

        depths = result['depths']
        confidences = result.get('confidences', [None] * len(depths))

        # Fill None confidences with ones
        for i, conf in enumerate(confidences):
            if conf is None:
                confidences[i] = np.ones_like(depths[i])

        self.logger.info(
            f"  Got {len(depths)} depth maps, "
            f"is_metric={result.get('is_metric', True)}"
        )

        return MultiViewDepthResult(
            depths=depths,
            confidences=confidences,
            is_metric=result.get('is_metric', True),
        )
