"""
Depth Service 客户端
连接到 DA3 深度估计服务（端口 5050）

Usage:
    from utils.depth_client import DepthClient

    client = DepthClient(port=5050)

    # 单张图像推理
    depth = client.infer(image)  # PIL.Image

    # 批量推理
    depths = client.batch_infer([img1, img2, img3])
"""

import requests
import numpy as np
import base64
import io
from PIL import Image
from typing import List, Dict, Any, Optional


class DepthClient:
    """深度估计服务客户端"""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 5050,
        timeout: int = 30
    ):
        """
        Args:
            host: 服务主机地址
            port: 服务端口
            timeout: 请求超时时间（秒）
        """
        self.base_url = f"http://{host}:{port}"
        self.timeout = timeout
        self.session = requests.Session()

    @staticmethod
    def encode_image(image: Image.Image) -> str:
        """Encode one input before it enters the serialized GPU queue."""
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("ascii")

    @staticmethod
    def decode_result(
        result: Dict[str, Any],
        *,
        use_binary: bool = True,
    ) -> Dict[str, Any]:
        """Decode a service response after the GPU queue has been released."""
        result = dict(result)
        if 'error' in result:
            raise RuntimeError(f"Depth service error: {result['error']}")
        if use_binary and 'depth_base64' in result:
            depth_bytes = base64.b64decode(result['depth_base64'])
            result['depth'] = np.load(
                io.BytesIO(depth_bytes),
                allow_pickle=False,
            )
        else:
            result['depth'] = np.array(result['depth'], dtype=np.float32)

        if 'confidence_base64' in result:
            conf_bytes = base64.b64decode(result['confidence_base64'])
            conf_data = np.load(io.BytesIO(conf_bytes), allow_pickle=False)
            result['confidence'] = (
                conf_data['conf'] if 'conf' in conf_data else conf_data
            )
        elif 'confidence' in result and result['confidence'] is not None:
            result['confidence'] = np.asarray(
                result['confidence'], dtype=np.float32,
            )
        else:
            result['confidence'] = None

        result.setdefault('is_metric', 0)
        if 'depth_vis' in result:
            img_data = base64.b64decode(result['depth_vis'])
            result['depth_vis'] = Image.open(io.BytesIO(img_data))
        return result

    @classmethod
    def decode_results(
        cls,
        results: List[Dict[str, Any]],
        *,
        use_binary: bool = True,
    ) -> List[Dict[str, Any]]:
        return [
            cls.decode_result(result, use_binary=use_binary)
            for result in results
        ]

    def health_check(self) -> Dict[str, Any]:
        """
        健康检查

        Returns:
            dict: {
                'status': 'healthy',
                'model_loaded': True,
                'device': 'cuda'
            }
        """
        try:
            response = self.session.get(
                f"{self.base_url}/health",
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {
                'status': 'error',
                'error': str(e)
            }

    def infer(
        self,
        image: Image.Image,
        resolution: int = 504,
        return_vis: bool = False,
        use_binary: bool = True
    ) -> Dict[str, Any]:
        """
        单张图像深度推理

        Args:
            image: PIL.Image 对象
            resolution: 处理分辨率
            return_vis: 是否返回可视化图像
            use_binary: 使用二进制传输（推荐，快 8-10倍）

        Returns:
            dict: {
                'depth': np.ndarray [H, W],
                'shape': [H, W],
                'min': float,
                'max': float,
                'mean': float,
                'depth_vis': PIL.Image (optional)
            }
        """
        return self.infer_prepared(
            self.encode_image(image),
            resolution=resolution,
            return_vis=return_vis,
            use_binary=use_binary,
            decode=True,
        )

    def infer_prepared(
        self,
        encoded_image: str,
        resolution: int = 504,
        return_vis: bool = False,
        use_binary: bool = True,
        *,
        decode: bool = True,
    ) -> Dict[str, Any]:
        """Send an already encoded image, optionally deferring response decode."""
        payload = {
            'image': encoded_image,
            'resolution': resolution,
            'return_vis': return_vis,
            'binary_response': use_binary
        }

        response = self.session.post(
            f"{self.base_url}/infer",
            json=payload,
            timeout=self.timeout
        )
        response.raise_for_status()
        result = response.json()
        return (
            self.decode_result(result, use_binary=use_binary)
            if decode else result
        )

    def batch_infer(
        self,
        images: List[Image.Image],
        resolution: int = 504,
        return_vis: bool = False,
        use_binary: bool = True
    ) -> List[Dict[str, Any]]:
        """
        批量图像深度推理

        Args:
            images: PIL.Image 对象列表
            resolution: 处理分辨率
            return_vis: 是否返回可视化图像
            use_binary: 使用二进制传输（推荐，快 8-10倍）

        Returns:
            list of dict: [
                {'depth': np.ndarray, 'shape': [H, W], ...},
                ...
            ]
        """
        return self.batch_infer_prepared(
            [self.encode_image(image) for image in images],
            resolution=resolution,
            return_vis=return_vis,
            use_binary=use_binary,
            decode=True,
        )

    def batch_infer_prepared(
        self,
        encoded_images: List[str],
        resolution: int = 504,
        return_vis: bool = False,
        use_binary: bool = True,
        *,
        decode: bool = True,
    ) -> List[Dict[str, Any]]:
        """Send pre-encoded independent inputs in one exact transport."""
        if not encoded_images:
            return []
        payload = {
            'images': encoded_images,
            'resolution': resolution,
            'return_vis': return_vis,
            'binary_response': use_binary
        }

        response = self.session.post(
            f"{self.base_url}/batch_infer",
            json=payload,
            timeout=self.timeout * len(encoded_images)
        )
        response.raise_for_status()
        payload_result = response.json()
        if 'error' in payload_result:
            raise RuntimeError(
                f"Depth service error: {payload_result['error']}"
            )
        results = payload_result.get('results', [])
        if len(results) != len(encoded_images):
            raise RuntimeError(
                "Depth service returned "
                f"{len(results)} results for {len(encoded_images)} inputs"
            )
        return (
            self.decode_results(results, use_binary=use_binary)
            if decode else results
        )

    def infer_multi_view(
        self,
        images: List[Image.Image],
        intrinsics: List[np.ndarray],
        extrinsics: List[np.ndarray],
        resolution: int = 504,
        use_binary: bool = True,
    ) -> Dict[str, Any]:
        """
        Multi-view consistent depth estimation using DA3.

        Args:
            images: list of PIL Images
            intrinsics: list of (3, 3) camera intrinsic matrices
            extrinsics: list of (4, 4) camera-to-world transforms
            resolution: processing resolution
            use_binary: use binary transfer

        Returns:
            dict with:
                'depths': list of np.ndarray (H, W) per-frame depth
                'confidences': list of np.ndarray (H, W) per-frame confidence
                'is_metric': bool
        """
        base64_images = []
        for image in images:
            buffered = io.BytesIO()
            image.save(buffered, format="PNG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode()
            base64_images.append(img_base64)

        payload = {
            'images': base64_images,
            'intrinsics': [k.tolist() for k in intrinsics],
            'extrinsics': [e.tolist() for e in extrinsics],
            'resolution': resolution,
            'binary_response': use_binary,
        }

        response = self.session.post(
            f"{self.base_url}/infer_multi_view",
            json=payload,
            timeout=self.timeout * len(images),
        )
        response.raise_for_status()

        result = response.json()
        depths = []
        confidences = []

        for item in result.get('results', []):
            if use_binary and 'depth_base64' in item:
                depth_bytes = base64.b64decode(item['depth_base64'])
                depths.append(np.load(io.BytesIO(depth_bytes)))
            else:
                depths.append(np.array(item['depth'], dtype=np.float32))

            if 'confidence_base64' in item:
                conf_bytes = base64.b64decode(item['confidence_base64'])
                conf_data = np.load(io.BytesIO(conf_bytes))
                confidences.append(
                    conf_data['conf'] if 'conf' in conf_data else conf_data
                )
            else:
                confidences.append(None)

        return {
            'depths': depths,
            'confidences': confidences,
            'is_metric': bool(result.get('is_metric', 0)),
        }

    def memory_stats(self) -> Dict[str, Any]:
        response = self.session.get(
            f"{self.base_url}/memory_stats",
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def trim_cache(self) -> Dict[str, Any]:
        response = self.session.post(
            f"{self.base_url}/trim_cache",
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def is_available(self) -> bool:
        """检查服务是否可用"""
        try:
            health = self.health_check()
            return health.get('status') == 'healthy' and health.get('model_loaded', False)
        except:
            return False

    def __repr__(self):
        return f"DepthClient(url={self.base_url}, available={self.is_available()})"


# 便捷函数
def create_depth_client(host: str = "localhost", port: int = 5050) -> DepthClient:
    """创建深度客户端"""
    return DepthClient(host=host, port=port)
