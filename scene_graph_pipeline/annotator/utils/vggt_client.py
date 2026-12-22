"""
VGGT Client - Visual Geometry Grounded Transformer

Experimental client for VGGT server providing:
- Camera pose estimation (R, t per frame)
- Metric depth maps
- Dense 3D point maps

VGGT (CVPR 2025 Best Paper): https://arxiv.org/abs/2503.11651
Server setup: https://github.com/facebookresearch/vggt

Usage:
    client = VGGTClient(host="localhost", port=5060)
    if client.is_available():
        result = client.predict(images)
        poses = result['camera_poses']   # List of (4, 4) cam2world
        depths = result['depth_maps']    # List of (H, W) metric depth
"""

import base64
import io
import logging
import numpy as np
from typing import List, Optional, Dict
from PIL import Image

from annotator.utils.geometry_result import GeometryResult

logger = logging.getLogger(__name__)


class VGGTClient:
    """Client for VGGT inference server."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5060,
        timeout: float = 30.0,
    ):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.base_url = f"http://{host}:{port}"

    def is_available(self) -> bool:
        """Check if VGGT server is running."""
        try:
            import requests
            resp = requests.get(
                f"{self.base_url}/health", timeout=5
            )
            return resp.status_code == 200
        except Exception:
            return False

    def _encode_image(self, img: Image.Image) -> str:
        """Encode PIL Image to base64 JPEG string."""
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def _decode_depth(self, data: str) -> np.ndarray:
        """Decode base64-encoded depth map to numpy array."""
        raw = base64.b64decode(data)
        return np.load(io.BytesIO(raw))

    def _decode_points(self, data: str) -> np.ndarray:
        """Decode base64-encoded point map to numpy array."""
        raw = base64.b64decode(data)
        return np.load(io.BytesIO(raw))

    def predict(
        self,
        images: List[Image.Image],
        return_points: bool = False,
    ) -> Dict[str, list]:
        """
        Run VGGT on a sequence of images.

        Args:
            images: list of PIL Images
            return_points: whether to return dense 3D point maps

        Returns:
            dict with keys:
                'camera_poses': list of (4, 4) np.ndarray (cam2world)
                'depth_maps': list of (H, W) np.ndarray (metric depth in meters)
                'point_maps': list of (H, W, 3) np.ndarray (optional, if return_points)
                'intrinsics': list of (3, 3) np.ndarray (estimated K matrices)
        """
        import requests

        encoded = [self._encode_image(img) for img in images]

        payload = {
            "images": encoded,
            "return_points": return_points,
        }

        resp = requests.post(
            f"{self.base_url}/predict",
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()

        return {
            "camera_poses": [np.array(p) for p in data["camera_poses"]],
            "depth_maps": [self._decode_depth(d) for d in data["depth_maps"]],
            "intrinsics": [np.array(k) for k in data["intrinsics"]],
            "point_maps": (
                [self._decode_points(p) for p in data.get("point_maps", [])]
                if return_points
                else []
            ),
        }

    def predict_geometry(self, images: List[Image.Image]) -> GeometryResult:
        """Return standardized geometry result, drop-in replacement for DA3 + SimplifiedCameraParams."""
        raw = self.predict(images, return_points=True)
        return GeometryResult(
            depths=raw["depth_maps"],
            intrinsics=raw["intrinsics"],
            extrinsics=raw["camera_poses"],
            point_maps=raw["point_maps"],
            source="vggt",
        )
