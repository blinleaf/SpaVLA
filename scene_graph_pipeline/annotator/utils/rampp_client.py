"""
RAM++ Client for Annotation Pipeline

Usage:
    from annotator.utils.rampp_client import RAMPlusClient

    client = RAMPlusClient(socket_path='/tmp/rampp.sock')
    result = client.recognize(image)
    print(result['tags_list'])  # ['cat', 'dog', 'person', ...]
"""

import socket
import struct
import pickle
import numpy as np
from PIL import Image
from typing import Optional, List, Dict, Union
import logging

logger = logging.getLogger(__name__)


class RAMPlusClient:
    """RAM++ (Recognize Anything Plus Plus) Socket客户端"""

    def __init__(
        self,
        socket_path: Optional[str] = '/tmp/rampp.sock',
        host: Optional[str] = None,
        port: Optional[int] = None
    ):
        """
        初始化RAM++客户端

        Args:
            socket_path: Unix socket路径（优先使用）
            host: TCP主机地址
            port: TCP端口
        """
        self.socket_path = socket_path
        self.host = host
        self.port = port
        self.use_unix = socket_path is not None and host is None

        if self.use_unix:
            logger.debug(f"RAMPlusClient using Unix socket: {socket_path}")
        else:
            logger.debug(f"RAMPlusClient using TCP: {host}:{port}")

    def _connect(self):
        """建立Socket连接"""
        if self.use_unix:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(self.socket_path)
        else:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect((self.host, self.port))
        return sock

    def _send_message(self, sock, data):
        """发送消息（长度前缀 + pickle数据）"""
        serialized = pickle.dumps(data)
        length = len(serialized)
        sock.sendall(struct.pack('>I', length))
        sock.sendall(serialized)

    def _recv_message(self, sock):
        """接收消息"""
        length_bytes = self._recv_exact(sock, 4)
        if not length_bytes:
            return None

        length = struct.unpack('>I', length_bytes)[0]
        data_bytes = self._recv_exact(sock, length)
        if not data_bytes:
            return None

        return pickle.loads(data_bytes)

    def _recv_exact(self, sock, n):
        """精确接收n字节"""
        data = b''
        while len(data) < n:
            chunk = sock.recv(n - len(data))
            if not chunk:
                return None
            data += chunk
        return data

    def recognize(
        self,
        image: Union[np.ndarray, Image.Image],
        return_chinese: bool = True
    ) -> Dict:
        """
        识别图像中的物体标签

        Args:
            image: PIL.Image或numpy数组 (H, W, 3) RGB格式
            return_chinese: 是否返回中文标签

        Returns:
            {
                'tags': str,                # 英文标签，'|'分隔
                'tags_chinese': str,        # 中文标签，'|'分隔
                'tags_list': List[str],     # 英文标签列表
                'tags_chinese_list': List[str],  # 中文标签列表
                'num_tags': int             # 标签数量
            }

        Example:
            >>> client = RAMPlusClient()
            >>> result = client.recognize(image)
            >>> print(result['tags_list'])
            ['cup', 'table', 'person', 'chair']
        """
        # 转换为numpy
        if isinstance(image, Image.Image):
            image = np.array(image)

        request = {
            'command': 'recognize',
            'image': image,
            'return_chinese': return_chinese
        }

        sock = self._connect()
        try:
            self._send_message(sock, request)
            response = self._recv_message(sock)
        finally:
            sock.close()

        if response is None:
            raise RuntimeError("No response from server")

        if 'error' in response:
            raise RuntimeError(f"Server error: {response['error']}")

        return response

    def batch_recognize(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        return_chinese: bool = True
    ) -> List[Dict]:
        """
        批量识别多张图像

        Args:
            images: 图像列表
            return_chinese: 是否返回中文标签

        Returns:
            识别结果列表，每个元素与recognize返回格式相同
        """
        # 转换所有图像为numpy
        images_np = []
        for img in images:
            if isinstance(img, Image.Image):
                images_np.append(np.array(img))
            else:
                images_np.append(img)

        request = {
            'command': 'batch_recognize',
            'images': images_np,
            'return_chinese': return_chinese
        }

        sock = self._connect()
        try:
            self._send_message(sock, request)
            response = self._recv_message(sock)
        finally:
            sock.close()

        if response is None:
            raise RuntimeError("No response from server")

        if 'error' in response:
            raise RuntimeError(f"Server error: {response['error']}")

        return response['results']

    def health_check(self) -> Dict:
        """
        检查服务健康状态

        Returns:
            {
                'status': 'ok',
                'device': str,
                'model_loaded': bool
            }
        """
        request = {'command': 'health'}

        sock = self._connect()
        try:
            self._send_message(sock, request)
            response = self._recv_message(sock)
        finally:
            sock.close()

        return response

    def get_tags_for_grounding(
        self,
        image: Union[np.ndarray, Image.Image],
        filter_tags: Optional[List[str]] = None
    ) -> str:
        """
        获取用于Grounding DINO的文本prompt

        Args:
            image: 输入图像
            filter_tags: 要过滤掉的标签列表（如 ['sky', 'wall', 'floor'] 等背景标签）

        Returns:
            格式化的prompt字符串，如 "cup . table . person ."
        """
        result = self.recognize(image, return_chinese=False)
        tags = result['tags_list']

        # 过滤背景/不相关标签
        if filter_tags:
            tags = [t for t in tags if t.lower() not in [f.lower() for f in filter_tags]]

        # 格式化为Grounding DINO prompt
        prompt = " . ".join(tags) + " ."
        return prompt


# 便捷函数
def create_rampp_client(
    socket_path: str = '/tmp/rampp.sock',
    host: Optional[str] = None,
    port: Optional[int] = None
) -> RAMPlusClient:
    """创建RAM++客户端"""
    return RAMPlusClient(socket_path=socket_path, host=host, port=port)
