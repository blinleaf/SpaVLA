"""
CoTracker3 Service Client
客户端工具，用于调用 CoTracker3 后台服务

Usage:
    from utils.cotracker_client import CoTrackerClient

    client = CoTrackerClient(url="http://localhost:5051")
    tracks, visibility = client.track(video_frames, query_points)
"""

import requests
import numpy as np
import logging
from typing import List, Tuple, Optional


class CoTrackerClient:
    """CoTracker3 服务客户端"""

    def __init__(self, url: str = "http://localhost:5051", timeout: int = 300):
        """
        Args:
            url: 服务地址
            timeout: 请求超时时间（秒）
        """
        self.url = url.rstrip('/')
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)
        self.session = requests.Session()

    def health_check(self) -> bool:
        """检查服务是否可用"""
        try:
            response = self.session.get(f"{self.url}/health", timeout=5)
            if response.status_code == 200:
                data = response.json()
                self.logger.info(f"✓ CoTracker service is healthy: {data}")
                return True
            else:
                self.logger.warning(f"Service returned {response.status_code}")
                return False
        except Exception as e:
            self.logger.warning(f"Health check failed: {e}")
            return False

    def track(
        self,
        video: np.ndarray,
        queries: np.ndarray,
        backward_tracking: bool = True,
        grid_size: int = 0,
        use_binary: bool = True
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        追踪点

        Args:
            video: 视频帧 (T, H, W, C) uint8
            queries: 查询点 (N, 3) 格式为 [t, x, y]
            backward_tracking: 是否双向追踪
            grid_size: 网格大小（0表示只追踪查询点）
            use_binary: 使用二进制传输（大幅减少网络开销）

        Returns:
            tracks: (T, N, 2) 追踪轨迹
            visibility: (T, N) 可见性
        """
        try:
            self.logger.info(f"Sending tracking request: video={video.shape}, queries={queries.shape}")

            if use_binary:
                # 二进制传输模式（推荐，快10-20倍）
                import base64
                import io

                # 编码 video
                video_io = io.BytesIO()
                np.save(video_io, video)
                video_b64 = base64.b64encode(video_io.getvalue()).decode('utf-8')

                # 编码 queries
                queries_io = io.BytesIO()
                np.save(queries_io, queries)
                queries_b64 = base64.b64encode(queries_io.getvalue()).decode('utf-8')

                payload = {
                    'video_base64': video_b64,
                    'queries_base64': queries_b64,
                    'backward_tracking': backward_tracking,
                    'grid_size': grid_size,
                    'binary_response': True
                }
            else:
                # JSON 传输模式（慢，但兼容性好）
                payload = {
                    'video': video.tolist(),
                    'queries': queries.tolist(),
                    'backward_tracking': backward_tracking,
                    'grid_size': grid_size,
                    'binary_response': False
                }

            # 发送请求
            response = self.session.post(
                f"{self.url}/track",
                json=payload,
                timeout=self.timeout
            )

            if response.status_code == 200:
                data = response.json()

                if use_binary:
                    # 解码二进制响应
                    import base64
                    import io

                    tracks_bytes = base64.b64decode(data['tracks_base64'])
                    tracks = np.load(io.BytesIO(tracks_bytes))

                    vis_bytes = base64.b64decode(data['visibility_base64'])
                    visibility = np.load(io.BytesIO(vis_bytes))
                else:
                    # 解析 JSON 响应
                    tracks = np.array(data['tracks'])
                    visibility = np.array(data['visibility'])

                self.logger.info(f"✓ Tracking completed:")
                self.logger.info(f"  Inference: {data.get('inference_time', 0):.3f}s")
                self.logger.info(f"  Total: {data['processing_time']:.3f}s")
                self.logger.info(f"  Tracks: {tracks.shape}, Visibility: {visibility.shape}")

                return tracks, visibility
            else:
                self.logger.error(f"Tracking failed: {response.status_code} - {response.text}")
                return None, None

        except requests.exceptions.Timeout:
            self.logger.error(f"Request timeout after {self.timeout}s")
            return None, None
        except Exception as e:
            self.logger.error(f"Tracking error: {e}")
            import traceback
            traceback.print_exc()
            return None, None

    def track_batch(
        self,
        videos: List[np.ndarray],
        queries_list: List[np.ndarray],
        backward_tracking: bool = True
    ) -> Optional[List[Tuple[np.ndarray, np.ndarray]]]:
        """
        批量追踪

        Args:
            videos: 视频列表
            queries_list: 每个视频的查询点列表
            backward_tracking: 是否双向追踪

        Returns:
            List of (tracks, visibility) tuples
        """
        try:
            payload = {
                'videos': [v.tolist() for v in videos],
                'queries': [q.tolist() for q in queries_list],
                'backward_tracking': backward_tracking
            }

            self.logger.info(f"Sending batch tracking request: {len(videos)} videos")

            response = self.session.post(
                f"{self.url}/track_batch",
                json=payload,
                timeout=self.timeout
            )

            if response.status_code == 200:
                data = response.json()
                results = []
                for result in data['results']:
                    tracks = np.array(result['tracks'])
                    visibility = np.array(result['visibility'])
                    results.append((tracks, visibility))

                self.logger.info(f"✓ Batch tracking completed in {data['total_processing_time']:.3f}s")
                return results
            else:
                self.logger.error(f"Batch tracking failed: {response.status_code}")
                return None

        except Exception as e:
            self.logger.error(f"Batch tracking error: {e}")
            return None

    def memory_stats(self):
        response = self.session.get(
            f"{self.url}/memory_stats",
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def trim_cache(self):
        response = self.session.post(
            f"{self.url}/trim_cache",
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()


def create_cotracker_client(url: str = "http://localhost:5051") -> Optional[CoTrackerClient]:
    """
    创建 CoTracker 客户端（工厂函数）

    Args:
        url: 服务地址

    Returns:
        CoTrackerClient 实例，如果服务不可用则返回 None
    """
    client = CoTrackerClient(url)

    if client.health_check():
        return client
    else:
        logging.warning(f"CoTracker service at {url} is not available")
        return None
