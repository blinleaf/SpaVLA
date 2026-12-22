#!/usr/bin/env python
"""
Qwen3-VL Socket Client
只传输文件路径，传输成本 ~100 bytes/图
"""
import socket
import json
import struct

class Qwen3VLClient:
    def __init__(self, host='localhost', port=5055, timeout=300):
        """
        Args:
            host: 服务端地址
            port: 服务端端口
            timeout: 超时时间（秒）
        """
        self.host = host
        self.port = port
        self.timeout = timeout

    def _send_request(self, sock, data):
        """发送请求（长度前缀 + JSON）"""
        request = json.dumps(data).encode('utf-8')
        # 发送 4 字节长度前缀
        sock.sendall(struct.pack('>I', len(request)))
        # 发送 JSON 数据
        sock.sendall(request)

    def _recv_response(self, sock):
        """接收响应（长度前缀 + JSON）"""
        # 接收 4 字节长度前缀
        raw_len = self._recv_exact(sock, 4)
        if not raw_len:
            raise ConnectionError("Failed to receive response length")
        msg_len = struct.unpack('>I', raw_len)[0]

        # 接收 JSON 数据
        data = self._recv_exact(sock, msg_len)
        if not data:
            raise ConnectionError("Failed to receive response data")

        return json.loads(data.decode('utf-8'))

    def _recv_exact(self, sock, n):
        """精确接收 n 字节"""
        data = b''
        while len(data) < n:
            chunk = sock.recv(n - len(data))
            if not chunk:
                return None
            data += chunk
        return data

    def _call(self, request):
        """通用调用方法"""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)

        try:
            sock.connect((self.host, self.port))
            self._send_request(sock, request)
            response = self._recv_response(sock)

            if not response.get('success', False):
                raise RuntimeError(f"Server error: {response.get('error', 'Unknown error')}")

            return response
        finally:
            sock.close()

    def caption(self, image_path, prompt='Describe this image.', max_tokens=128):
        """
        单图 caption
        Args:
            image_path: 图像文件路径（服务端可访问）
            prompt: 提示词
            max_tokens: 最大生成 token 数
        Returns:
            str: caption 结果
        """
        response = self._call({
            'method': 'caption',
            'image_path': image_path,
            'prompt': prompt,
            'max_tokens': max_tokens
        })
        return response['caption']

    def batch_caption(self, image_paths, prompt='List all objects.', max_tokens=128):
        """
        批量 caption
        Args:
            image_paths: 图像文件路径列表
            prompt: 提示词
            max_tokens: 最大生成 token 数
        Returns:
            list: caption 结果列表
        """
        response = self._call({
            'method': 'batch_caption',
            'image_paths': image_paths,
            'prompt': prompt,
            'max_tokens': max_tokens
        })
        return response['captions']

    def health_check(self):
        """健康检查"""
        response = self._call({'method': 'health'})
        return response

# 使用示例
if __name__ == '__main__':
    client = Qwen3VLClient(host='localhost', port=5055)

    # 健康检查
    try:
        health = client.health_check()
        print(f"✅ Server status: {health}")
    except Exception as e:
        print(f"❌ Server not available: {e}")
        exit(1)

    # 单图 caption（只传路径，传输 ~100 bytes）
    import sys
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        caption = client.caption(
            image_path,
            prompt='List all objects visible in this image.'
        )
        print(f"\n📷 Image: {image_path}")
        print(f"📝 Caption: {caption}")
    else:
        print("Usage: python qwen3vl_client.py <image_path>")
