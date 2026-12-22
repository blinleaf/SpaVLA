"""
Grounded SAM 2 Socket客户端
连接socket服务进行检测和分割

Features:
- Unix Socket通信（比HTTP快10倍）
- 直接传输numpy数组（无需base64编码）
- 支持仅检测和检测+分割两种模式

Usage:
    from annotator.utils.grounded_sam2_client import GroundedSAM2Client

    # 创建客户端
    client = GroundedSAM2Client(socket_path='/tmp/grounded_sam2.sock')

    # 检测 + 分割
    result = client.detect_and_segment(image, "robot gripper . cup .")

    # 仅检测
    result = client.detect_only(image, "robot gripper . cup .")
"""

import base64
import io
import pickle
import logging
import socket
import struct
import threading
from typing import Optional, Dict, List, Tuple, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class _NumpyCompatUnpickler(pickle.Unpickler):
    """Read NumPy 2 payloads in the NumPy 1.x annotator environment."""

    def find_class(self, module, name):
        # NumPy 2 moved private implementation modules from ``numpy.core`` to
        # ``numpy._core``.  The service currently runs NumPy 2 while the
        # annotator intentionally remains on NumPy 1.26, whose equivalent
        # implementation lives under the old path.
        if module == 'numpy._core' or module.startswith('numpy._core.'):
            module = 'numpy.core' + module[len('numpy._core'):]
        return super().find_class(module, name)


class GroundedSAM2Client:
    """Grounded SAM 2客户端（Socket通信）"""

    def __init__(
        self,
        socket_path: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        timeout: float = 900.0,
        max_message_bytes: int = 2 * 1024 ** 3,
    ):
        """
        初始化客户端

        Args:
            socket_path: Unix socket路径（同机器使用，推荐）
                例如: '/tmp/grounded_sam2.sock'
            host: TCP主机地址（跨机器使用）
            port: TCP端口
        """
        if socket_path is None and (host is None or port is None):
            raise ValueError("Must specify either socket_path or (host, port)")

        if socket_path and host:
            raise ValueError("Cannot specify both socket_path and host")

        self.socket_path = socket_path
        self.host = host
        self.port = port
        self.timeout = float(timeout)
        self.max_message_bytes = int(max_message_bytes)
        self.backend_name = "grounded_sam2"
        self.prepare_grounding_images = True
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if self.max_message_bytes <= 0:
            raise ValueError("max_message_bytes must be positive")
        self.sock = None
        self._connected = False
        self._io_lock = threading.Lock()

    def connect(self):
        """连接到服务器"""
        if self._connected and self.sock:
            return

        try:
            if self.socket_path:
                # Unix Socket
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.sock.settimeout(self.timeout)
                self.sock.connect(self.socket_path)
                logger.info(f"Connected to Unix socket: {self.socket_path}")
            else:
                # TCP Socket
                self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.sock.settimeout(self.timeout)
                self.sock.connect((self.host, self.port))
                logger.info(f"Connected to TCP socket: {self.host}:{self.port}")

            self._connected = True

        except Exception as e:
            self._close_socket()
            logger.error(f"Failed to connect: {e}")
            raise

    def disconnect(self):
        """断开连接"""
        lock = getattr(self, '_io_lock', None)
        if lock is None:
            self._close_socket()
            return
        with lock:
            self._close_socket()

    def _close_socket(self):
        sock = getattr(self, 'sock', None)
        if sock:
            try:
                sock.close()
            except OSError:
                pass
            finally:
                self.sock = None
                self._connected = False
                logger.info("Disconnected")
        else:
            self.sock = None
            self._connected = False

    def send_message(self, data):
        """发送消息（长度前缀 + pickle数据）"""
        if not self._connected:
            self.connect()

        try:
            # 序列化
            serialized = pickle.dumps(
                data,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

            # 发送长度（4字节，big-endian）
            length = len(serialized)
            if length > self.max_message_bytes:
                raise RuntimeError(
                    f"Grounded-SAM2 request too large: {length} bytes "
                    f"> {self.max_message_bytes}"
                )
            self.sock.sendall(struct.pack('>I', length))

            # 发送数据
            self.sock.sendall(serialized)

        except Exception as e:
            logger.error(f"Failed to send message: {e}")
            self._close_socket()
            raise

    def recv_message(self):
        """接收消息（长度前缀 + pickle数据）"""
        try:
            # 接收长度（4字节）
            length_bytes = self._recv_exact(4)
            if not length_bytes:
                self._close_socket()
                return None

            length = struct.unpack('>I', length_bytes)[0]
            if length > self.max_message_bytes:
                raise RuntimeError(
                    f"Grounded-SAM2 response too large: {length} bytes "
                    f"> {self.max_message_bytes}"
                )

            # 接收数据
            data_bytes = self._recv_exact(length)
            if not data_bytes:
                self._close_socket()
                return None

            # 反序列化
            return _NumpyCompatUnpickler(io.BytesIO(data_bytes)).load()

        except Exception as e:
            logger.error(f"Failed to receive message: {e}")
            self._close_socket()
            raise

    def _recv_exact(self, n):
        """精确接收n字节"""
        data = bytearray(n)
        view = memoryview(data)
        offset = 0
        while offset < n:
            received = self.sock.recv_into(view[offset:], n - offset)
            if received == 0:
                return None
            offset += received
        return bytes(data)

    def _roundtrip(self, request):
        """Keep one request/response pair atomic on the persistent socket."""
        with self._io_lock:
            self.send_message(request)
            response = self.recv_message()
        if response is None:
            raise RuntimeError("No response from Grounded-SAM2 server")
        return response

    @staticmethod
    def encode_grounding_image(image: Union[np.ndarray, Image.Image]) -> str:
        """Match the service's GroundingDINO PNG preparation exactly."""
        image_np = np.asarray(image)
        if image_np.dtype != np.uint8:
            if image_np.max() <= 1.0:
                image_np = (image_np * 255).astype(np.uint8)
            else:
                image_np = image_np.astype(np.uint8)
        buffered = io.BytesIO()
        Image.fromarray(image_np).save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    # When the scheduler runs SAM2 alone it is the primary segmenter.
    # Keep routing through the same transport, including any client overrides.
    def detect_and_segment_primary(self, image, text_prompt, **kwargs):
        return self.detect_and_segment(image, text_prompt, **kwargs)

    def detect_and_segment_batch_primary(self, items):
        return self.detect_and_segment_batch(items)

    def segment_from_box_primary(self, image, box_xyxy, **kwargs):
        return self.segment_from_box(image, box_xyxy, **kwargs)

    def segment_from_box_batch_primary(self, items):
        return self.segment_from_box_batch(items)

    def detect_only(self, image: Union[np.ndarray, Image.Image], text_prompt: str,
                   box_threshold: float = 0.25,
                   text_threshold: float = 0.20,
                   max_detections: int = 50,
                   grounding_image_base64: Optional[str] = None) -> Dict:
        """
        仅检测，不分割（速度更快）

        Args:
            image: (H, W, 3) uint8 numpy数组 或 PIL Image
            text_prompt: 文本提示，如 "robot gripper . cup . plate ."
            box_threshold: 检测框阈值（默认0.25）
            text_threshold: 文本匹配阈值（默认0.20）
            max_detections: 最大检测数量（默认50）

        Returns:
            {
                'boxes': np.ndarray (N, 4) float32,  # xyxy格式，像素坐标
                'detection_scores': np.ndarray (N,) float32,   # 检测置信度
                'labels': List[str],                  # 标签列表
                'num_detections': int                 # 检测数量
            }
        """
        # Convert PIL Image to numpy array if needed
        if isinstance(image, Image.Image):
            image = np.array(image)

        request = {
            'command': 'detect_only',
            'image': image,
            'text_prompt': text_prompt,
            'box_threshold': box_threshold,
            'text_threshold': text_threshold,
            'max_detections': max_detections,
            'grounding_image_base64': grounding_image_base64,
        }

        response = self._roundtrip(request)
        if 'error' in response:
            raise RuntimeError(f"Server error: {response['error']}")

        return response

    def detect_and_segment(self, image: Union[np.ndarray, Image.Image], text_prompt: str,
                          box_threshold: float = 0.25,
                          text_threshold: float = 0.20,
                          max_detections: int = 50,
                          grounding_image_base64: Optional[str] = None) -> Dict:
        """
        检测 + 分割（完整pipeline）

        Args:
            image: (H, W, 3) uint8 numpy数组 或 PIL Image
            text_prompt: 文本提示，如 "robot gripper . cup . plate ."
            box_threshold: 检测框阈值（默认0.25）
            text_threshold: 文本匹配阈值（默认0.20）
            max_detections: 最大检测数量（默认50）

        Returns:
            {
                'boxes': np.ndarray (N, 4) float32,      # xyxy格式，像素坐标
                'detection_scores': np.ndarray (N,) float32,       # 检测置信度
                'sam_scores': np.ndarray (N,) float32,  # mask置信度
                'labels': List[str],                      # 标签列表
                'masks': np.ndarray (N, H, W) bool,      # 分割masks
                'num_detections': int                     # 检测数量
            }
        """
        # Convert PIL Image to numpy array if needed
        if isinstance(image, Image.Image):
            image = np.array(image)

        request = {
            'command': 'detect_and_segment',
            'image': image,
            'text_prompt': text_prompt,
            'box_threshold': box_threshold,
            'text_threshold': text_threshold,
            'max_detections': max_detections,
            'grounding_image_base64': grounding_image_base64,
        }

        response = self._roundtrip(request)
        if 'error' in response:
            raise RuntimeError(f"Server error: {response['error']}")

        return response

    def detect_and_segment_batch(self, items: List[Dict]) -> List[Dict]:
        """Batch image/prompt pairs and allow server-side embedding reuse."""
        normalized = []
        for item_index, item in enumerate(items):
            image = item['image']
            if isinstance(image, Image.Image):
                image = np.asarray(image)
            normalized.append({
                'image': image,
                'text_prompt': item['text_prompt'],
                'box_threshold': item.get('box_threshold', 0.25),
                'text_threshold': item.get('text_threshold', 0.20),
                'max_detections': item.get('max_detections', 50),
                'group_key': item.get('group_key', item_index),
                'grounding_image_base64': item.get(
                    'grounding_image_base64'
                ),
            })
        response = self._roundtrip({
            'command': 'detect_and_segment_batch',
            'items': normalized,
        })
        if 'error' in response:
            raise RuntimeError(f"Server error: {response['error']}")
        results = response.get('results', [])
        if len(results) != len(items):
            raise RuntimeError(
                f"Server returned {len(results)} results for {len(items)} items"
            )
        return results

    def segment_from_box(
        self,
        image: Union[np.ndarray, Image.Image],
        box_xyxy,
        *,
        output_prob_thresh: float = 0.0,
        max_detections: int = 3,
    ) -> Dict:
        """Run SAM's visual box prompt without treating the box as a mask."""

        if isinstance(image, Image.Image):
            image = np.asarray(image)
        response = self._roundtrip({
            "command": "segment_from_box",
            "image": image,
            "box_xyxy": np.asarray(box_xyxy, dtype=np.float32),
            "output_prob_thresh": float(output_prob_thresh),
            "max_detections": int(max_detections),
        })
        if "error" in response:
            raise RuntimeError(f"Server error: {response['error']}")
        return response

    def segment_from_box_batch(self, items: List[Dict]) -> List[Dict]:
        """Batch independent SAM visual box prompts in one transport call."""

        normalized = []
        for item in items:
            image = item["image"]
            if isinstance(image, Image.Image):
                image = np.asarray(image)
            normalized.append({
                "image": image,
                "box_xyxy": np.asarray(item["box_xyxy"], dtype=np.float32),
                "output_prob_thresh": float(
                    item.get("output_prob_thresh", 0.0)
                ),
                "max_detections": int(item.get("max_detections", 3)),
            })
        response = self._roundtrip({
            "command": "segment_from_box_batch",
            "items": normalized,
        })
        if "error" in response:
            raise RuntimeError(f"Server error: {response['error']}")
        results = response.get("results", [])
        if len(results) != len(items):
            raise RuntimeError(
                f"Server returned {len(results)} results for {len(items)} items"
            )
        return results

    def detect_eef(self, image: np.ndarray,
                   box_threshold: float = 0.20,
                   text_threshold: float = 0.15,
                   grounding_image_base64: Optional[str] = None,
                   ) -> Optional[Tuple[float, float, float]]:
        """
        检测End-Effector（末端执行器）
        兼容GroundingDINO客户端的接口

        Args:
            image: (H, W, 3) uint8 numpy数组
            box_threshold: 检测框阈值
            text_threshold: 文本匹配阈值

        Returns:
            如果检测到EEF，返回 (cx, cy, score)
            否则返回 None
        """
        # 使用多个提示词提高召回率
        text_prompt = "robot gripper . robot hand . end effector . robot arm end ."

        result = self.detect_only(
            image,
            text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            max_detections=10,
            grounding_image_base64=grounding_image_base64,
        )

        if result['num_detections'] == 0:
            return None

        # 取置信度最高的检测框
        boxes = result['boxes']
        # 兼容新旧格式：新格式用detection_scores，旧格式用scores
        scores = result.get('detection_scores', result.get('scores', []))

        if len(scores) == 0:
            return None

        best_idx = np.argmax(scores)
        box = boxes[best_idx]
        score = scores[best_idx]

        # 计算中心点
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0

        return (cx, cy, float(score))

    def propagate_video_masks(
        self,
        frames: List[np.ndarray],
        init_masks: Dict[int, np.ndarray],
        init_frame_idx: int = 0
    ) -> Dict:
        """
        使用SAM2 Video Predictor传播masks到所有帧

        Args:
            frames: 视频帧列表 [(H, W, 3) uint8, ...]
            init_masks: 初始帧masks {obj_id: (H, W) bool}
            init_frame_idx: 初始帧索引

        Returns:
            {
                'masks': {obj_id: [mask_frame0, mask_frame1, ...]},
                'scores': {obj_id: [score0, score1, ...]},
                'num_frames': int,
                'num_objects': int
            }
        """
        request = {
            'command': 'propagate_video_masks',
            'frames': frames,
            'init_masks': init_masks,
            'init_frame_idx': init_frame_idx
        }

        response = self._roundtrip(request)
        if 'error' in response:
            raise RuntimeError(f"Server error: {response['error']}")

        return response

    def propagate_video_masks_multi_seed(
        self,
        frames: List[np.ndarray],
        init_masks_by_frame: Dict[int, Dict[int, np.ndarray]],
    ) -> Dict:
        """Use one SAM2 video state for all reference-frame seeds."""
        request = {
            'command': 'propagate_video_masks_multi_seed',
            'frames': frames,
            'init_masks_by_frame': init_masks_by_frame,
        }
        response = self._roundtrip(request)
        if 'error' in response:
            raise RuntimeError(f"Server error: {response['error']}")
        return response

    def memory_stats(self) -> Dict:
        return self._roundtrip({'command': 'memory_stats'})

    def health_check(self) -> Dict:
        try:
            stats = self.memory_stats()
            return {'status': 'healthy', 'model_loaded': True, **stats}
        except Exception as exc:
            return {'status': 'error', 'model_loaded': False, 'error': str(exc)}

    def trim_cache(self) -> Dict:
        return self._roundtrip({'command': 'trim_cache'})

    def __enter__(self):
        """支持with语句"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """支持with语句"""
        self.disconnect()

    def __del__(self):
        """析构函数"""
        try:
            self.disconnect()
        except Exception:
            # Destructors must never surface errors during interpreter
            # shutdown or after a partially initialized constructor.
            pass
