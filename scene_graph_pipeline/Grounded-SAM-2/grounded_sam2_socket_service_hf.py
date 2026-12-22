"""
Grounded SAM 2 Socket服务 (HuggingFace版)
使用Socket通信 + 调用HuggingFace GroundingDINO服务

Features:
- Unix Socket（同机器，最快）
- 直接传输numpy数组（无需base64）
- pickle序列化
- 调用HuggingFace GroundingDINO服务（高准确率）
- SAM 2.1 本地分割

Usage:
    # Unix Socket (推荐)
    python grounded_sam2_socket_service_hf.py --socket-path /tmp/gsam2_hf.sock --gpu 1

    # TCP Socket
    python grounded_sam2_socket_service_hf.py --port 5054 --gpu 1
"""

import os
import sys
import socket
import stat
import struct
import pickle
import argparse
import threading
import torch
import numpy as np
import requests
import base64
import gc
import io
import tempfile
import time
from pathlib import Path
from PIL import Image
import logging

# 添加路径
SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

# SAM 2
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from sam2.sam2_video_predictor import SAM2VideoPredictor

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def numpy_to_base64(image_np):
    """将numpy数组转换为base64（用于调用HF GroundingDINO服务）"""
    if image_np.dtype != np.uint8:
        if image_np.max() <= 1.0:
            image_np = (image_np * 255).astype(np.uint8)
        else:
            image_np = image_np.astype(np.uint8)

    image_pil = Image.fromarray(image_np)
    buffered = io.BytesIO()
    image_pil.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


def call_grounding_service(
    grounding_url,
    image_np,
    text_prompt,
    box_threshold,
    text_threshold,
    grounding_image_base64=None,
):
    """调用HuggingFace GroundingDINO服务"""
    image_b64 = grounding_image_base64 or numpy_to_base64(image_np)

    response = requests.post(
        f"{grounding_url}/detect",
        json={
            'image': image_b64,
            'text_prompt': text_prompt,
            'box_threshold': box_threshold,
            'text_threshold': text_threshold
        },
        timeout=30
    )

    if response.status_code != 200:
        raise RuntimeError(f"GroundingDINO service error: {response.text}")

    result = response.json()

    # 兼容性处理
    if 'logits' in result and 'scores' not in result:
        result['scores'] = result['logits']
    if 'phrases' in result and 'labels' not in result:
        result['labels'] = result['phrases']

    return result


def call_grounding_service_batch(grounding_url, items):
    """Run GroundingDINO as a real tensor batch for several image/prompt pairs."""
    response = requests.post(
        f"{grounding_url}/batch_detect",
        json={
            'images': [
                item.get('grounding_image_base64')
                or numpy_to_base64(item['image'])
                for item in items
            ],
            'text_prompt': [item['text_prompt'] for item in items],
            'box_threshold': items[0].get('box_threshold', 0.25),
            'text_threshold': items[0].get('text_threshold', 0.20),
            'max_batch_size': min(4, len(items)),
        },
        timeout=max(30, 15 * len(items)),
    )
    if response.status_code != 200:
        raise RuntimeError(f"GroundingDINO batch service error: {response.text}")
    results = response.json().get('results', [])
    if len(results) != len(items):
        raise RuntimeError(
            f"GroundingDINO returned {len(results)} results for {len(items)} items"
        )
    for result in results:
        if 'logits' in result and 'scores' not in result:
            result['scores'] = result['logits']
        if 'phrases' in result and 'labels' not in result:
            result['labels'] = result['phrases']
    return results


class GroundedSAM2SocketServer:
    """基于Socket的Grounded SAM2服务（HuggingFace GroundingDINO版）"""

    MAX_MESSAGE_BYTES = 2 * 1024 ** 3

    def __init__(self, sam2_predictor, grounding_url, device,
                 sam2_video_predictor=None, client_timeout_s=900.0):
        self.sam2_predictor = sam2_predictor
        self.sam2_video_predictor = sam2_video_predictor
        self.grounding_url = grounding_url
        self.device = device
        self.client_timeout_s = max(1.0, float(client_timeout_s))
        # SAM predictors are stateful and not safe to execute concurrently.
        # The client-side scheduler normally serializes work, while this lock
        # also protects against health probes and accidental bypass clients.
        self.request_lock = threading.Lock()
        self._lock = threading.Lock()  # 模型推理锁，保证线程安全

    def send_message(self, conn, data):
        """发送消息（长度前缀 + pickle数据）"""
        serialized = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
        length = len(serialized)
        if length > self.MAX_MESSAGE_BYTES:
            raise RuntimeError(
                f"response too large: {length} > {self.MAX_MESSAGE_BYTES}"
            )
        conn.sendall(struct.pack('>I', length))
        conn.sendall(serialized)

    def recv_message(self, conn):
        """接收消息（长度前缀 + pickle数据）"""
        length_bytes = self._recv_exact(conn, 4)
        if not length_bytes:
            return None

        length = struct.unpack('>I', length_bytes)[0]
        if length > self.MAX_MESSAGE_BYTES:
            raise RuntimeError(
                f"request too large: {length} > {self.MAX_MESSAGE_BYTES}"
            )
        data_bytes = self._recv_exact(conn, length)
        if not data_bytes:
            return None

        return pickle.loads(data_bytes)

    def _recv_exact(self, conn, n):
        """精确接收n字节"""
        data = bytearray(n)
        view = memoryview(data)
        offset = 0
        while offset < n:
            received = conn.recv_into(view[offset:], n - offset)
            if received == 0:
                return None
            offset += received
        return bytes(data)

    def process_request(self, request):
        """
        处理请求

        Request:
        {
            'command': 'detect_and_segment' | 'segment_from_boxes',
            'image': np.ndarray (H, W, 3),
            'text_prompt': str,  # 仅detect_and_segment需要
            'boxes': [[x1,y1,x2,y2], ...],  # 仅segment_from_boxes需要，归一化坐标
            'box_threshold': float,
            'text_threshold': float,
            'max_detections': int,
            'return_masks': bool
        }

        Response:
        {
            'boxes': [[x1, y1, x2, y2], ...],  # 归一化坐标
            'sam_scores': [...],
            'detection_scores': [...],
            'phrases': [...],
            'masks': np.ndarray (N, H, W) bool,  # 如果return_masks=True
            'num_detections': int
        }
        """
        try:
            command = request.get('command', 'detect_and_segment')
            if command == 'memory_stats':
                return self._memory_stats()
            if command == 'trim_cache':
                with self._lock:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                return {'status': 'ok', **self._memory_stats()}
            # Video propagation carries ``frames`` instead of one ``image``.
            # Dispatch it before accessing the single-image request fields.
            if command == 'propagate_video_masks':
                return self._handle_propagate_video(request)
            if command == 'propagate_video_masks_multi_seed':
                return self._handle_propagate_video_multi_seed(request)
            if command == 'detect_and_segment_batch':
                return self._handle_detect_and_segment_batch(request)

            image = request['image']  # (H, W, 3) RGB
            h, w = image.shape[:2]

            return_masks = (
                command != 'detect_only'
                and request.get('return_masks', True)
            )

            if command in {'detect_and_segment', 'detect_only'}:
                text_prompt = request['text_prompt']
                box_threshold = request.get('box_threshold', 0.25)
                text_threshold = request.get('text_threshold', 0.20)
                max_detections = request.get('max_detections', 50)

                logger.info(
                    f"[{command}] image: {image.shape}, prompt: '{text_prompt}'"
                )

                # 1. 调用HuggingFace GroundingDINO服务
                detection_result = call_grounding_service(
                    self.grounding_url,
                    image,
                    text_prompt,
                    box_threshold,
                    text_threshold,
                    request.get('grounding_image_base64'),
                )

                boxes_normalized = detection_result.get('boxes', [])
                detection_scores = detection_result.get('scores', [])
                phrases = detection_result.get('phrases', detection_result.get('labels', []))
                num_detected = len(boxes_normalized)

                logger.info(f"  → HF GroundingDINO detected: {num_detected} objects")

                if num_detected == 0:
                    return {
                        'boxes': [],
                        'sam_scores': [],
                        'detection_scores': [],
                        'phrases': [],
                        'masks': np.array([]),
                        'num_detections': 0
                    }

                # 限制数量
                if max_detections and num_detected > max_detections:
                    scores_array = np.array(detection_scores)
                    sorted_indices = np.argsort(scores_array)[::-1][:max_detections]
                    boxes_normalized = [boxes_normalized[i] for i in sorted_indices]
                    detection_scores = [detection_scores[i] for i in sorted_indices]
                    phrases = [phrases[i] for i in sorted_indices]
                    logger.info(f"  → Limited to top {max_detections}")

            elif command == 'segment_from_boxes':
                boxes_normalized = request['boxes']
                detection_scores = [1.0] * len(boxes_normalized)
                phrases = [''] * len(boxes_normalized)
                logger.info(f"[segment_from_boxes] {len(boxes_normalized)} boxes")

            else:
                raise ValueError(f"Unknown command: {command}")

            # 2. SAM 2.1 分割（加锁保证线程安全）
            if return_masks and len(boxes_normalized) > 0:
                # 转换为像素坐标
                input_boxes = []
                for box_norm in boxes_normalized:
                    x1, y1, x2, y2 = box_norm
                    input_boxes.append([x1 * w, y1 * h, x2 * w, y2 * h])
                input_boxes = np.array(input_boxes)

                logger.info(f"  → Running SAM 2.1 on {len(input_boxes)} boxes...")

                with self._lock, torch.inference_mode():
                    self.sam2_predictor.set_image(image)

                    all_masks = []
                    all_sam_scores = []

                    for box in input_boxes:
                        mask, score, _ = self.sam2_predictor.predict(
                            point_coords=None,
                            point_labels=None,
                            box=box.reshape(1, 4),
                            multimask_output=False,
                        )
                        all_masks.append(mask[0])  # (H, W)
                        all_sam_scores.append(score[0])

                masks = np.array(all_masks)  # (N, H, W)
                sam_scores = all_sam_scores

                logger.info(f"  → Generated {len(masks)} masks")
            else:
                masks = np.array([])
                sam_scores = [0.0] * len(boxes_normalized)

            return {
                'boxes': boxes_normalized,
                'sam_scores': sam_scores,
                'detection_scores': detection_scores,
                'phrases': phrases,
                'masks': masks,
                'num_detections': len(boxes_normalized)
            }

        except Exception as e:
            logger.error(f"Error processing request: {e}", exc_info=True)
            return {'error': str(e)}

    def _memory_stats(self):
        if not torch.cuda.is_available() or not str(self.device).startswith("cuda"):
            return {'available': False}
        index = torch.device(self.device).index
        if index is None:
            index = torch.cuda.current_device()
        return {
            'available': True,
            'device_index': int(index),
            'allocated_bytes': int(torch.cuda.memory_allocated(index)),
            'reserved_bytes': int(torch.cuda.memory_reserved(index)),
            'peak_allocated_bytes': int(torch.cuda.max_memory_allocated(index)),
            'peak_reserved_bytes': int(torch.cuda.max_memory_reserved(index)),
        }

    def _handle_detect_and_segment_batch(self, request):
        """Batch GroundingDINO and reuse SAM image embeddings by group key."""
        items = request.get('items', [])
        if not items:
            return {'results': []}
        normalized_items = []
        for item_index, item in enumerate(items):
            image = np.asarray(item['image'])
            normalized_items.append({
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
        try:
            detection_results = call_grounding_service_batch(
                self.grounding_url,
                normalized_items,
            )
            output = [None] * len(normalized_items)
            groups = {}
            for item_index, item in enumerate(normalized_items):
                groups.setdefault(item['group_key'], []).append(item_index)

            with self._lock, torch.inference_mode():
                for item_indices in groups.values():
                    image = normalized_items[item_indices[0]]['image']
                    h, w = image.shape[:2]
                    self.sam2_predictor.set_image(image)
                    for item_index in item_indices:
                        item = normalized_items[item_index]
                        detection = detection_results[item_index]
                        boxes = list(detection.get('boxes', []))
                        detection_scores = list(
                            detection.get('scores', detection.get('logits', []))
                        )
                        phrases = list(
                            detection.get(
                                'phrases',
                                detection.get('labels', []),
                            )
                        )
                        if (
                            item['max_detections']
                            and len(boxes) > item['max_detections']
                        ):
                            order = np.argsort(
                                np.asarray(detection_scores)
                            )[::-1][:item['max_detections']]
                            boxes = [boxes[index] for index in order]
                            detection_scores = [
                                detection_scores[index] for index in order
                            ]
                            phrases = [phrases[index] for index in order]

                        masks = []
                        sam_scores = []
                        for x1, y1, x2, y2 in boxes:
                            box = np.asarray(
                                [x1 * w, y1 * h, x2 * w, y2 * h],
                                dtype=np.float32,
                            )
                            mask, score, _ = self.sam2_predictor.predict(
                                point_coords=None,
                                point_labels=None,
                                box=box.reshape(1, 4),
                                multimask_output=False,
                            )
                            masks.append(mask[0])
                            sam_scores.append(float(score[0]))
                        output[item_index] = {
                            'boxes': boxes,
                            'sam_scores': sam_scores,
                            'detection_scores': detection_scores,
                            'phrases': phrases,
                            'masks': (
                                np.asarray(masks)
                                if masks else np.asarray([])
                            ),
                            'num_detections': len(boxes),
                        }
            return {'results': output}
        except Exception as exc:
            logger.error(
                "Batch detection/segmentation failed: %s",
                exc,
                exc_info=True,
            )
            return {'error': str(exc)}

    def _handle_propagate_video(self, request):
        """
        处理视频mask传播请求

        Request:
        {
            'command': 'propagate_video_masks',
            'frames': list of np.ndarray (H, W, 3),  # 视频帧列表
            'init_masks': dict {obj_id: np.ndarray (H, W) bool},  # 初始帧masks
            'init_frame_idx': int,  # 初始帧索引（默认0）
        }

        Response:
        {
            'masks': dict {obj_id: list of np.ndarray (H, W) bool},
            'scores': dict {obj_id: list of float},
            'num_frames': int,
            'num_objects': int
        }
        """
        if self.sam2_video_predictor is None:
            return {'error': 'SAM2 Video Predictor not loaded'}

        frames = request['frames']
        init_masks = request['init_masks']
        init_frame_idx = request.get('init_frame_idx', 0)

        n_frames = len(frames)
        n_objects = len(init_masks)
        logger.info(
            f"[propagate_video_masks] {n_frames} frames, "
            f"{n_objects} objects, init_frame={init_frame_idx}"
        )

        try:
            with self._lock, tempfile.TemporaryDirectory(
                    prefix='sam2-video-') as video_dir:
                # This SAM2 build accepts a JPEG directory in ``init_state``;
                # it does not accept an ``images=`` keyword.  The temporary
                # directory is local and removed as soon as propagation ends.
                for frame_idx, frame in enumerate(frames):
                    Image.fromarray(np.asarray(frame).astype(np.uint8)).save(
                        os.path.join(video_dir, f'{frame_idx:06d}.jpg'),
                        quality=95,
                    )
                state = self.sam2_video_predictor.init_state(
                    video_path=video_dir,
                    offload_video_to_cpu=True,
                )

                for obj_id, mask in init_masks.items():
                    self.sam2_video_predictor.add_new_mask(
                        inference_state=state,
                        frame_idx=init_frame_idx,
                        obj_id=int(obj_id),
                        mask=np.asarray(mask).astype(bool),
                    )

                all_masks = {obj_id: [None] * n_frames for obj_id in init_masks}
                all_scores = {obj_id: [0.0] * n_frames for obj_id in init_masks}
                for obj_id, mask in init_masks.items():
                    all_masks[obj_id][init_frame_idx] = np.asarray(mask).astype(bool)
                    all_scores[obj_id][init_frame_idx] = 1.0

                def collect(reverse):
                    iterator = self.sam2_video_predictor.propagate_in_video(
                        state,
                        start_frame_idx=init_frame_idx,
                        reverse=reverse,
                    )
                    for frame_idx, obj_ids, masks_out in iterator:
                        for obj_id, mask_logits in zip(obj_ids, masks_out):
                            obj_id = int(obj_id)
                            if obj_id not in all_masks:
                                continue
                            logits = mask_logits.squeeze(0)
                            binary = logits > 0.0
                            all_masks[obj_id][frame_idx] = binary.cpu().numpy()
                            if bool(binary.any()):
                                confidence = torch.sigmoid(logits[binary]).mean()
                                all_scores[obj_id][frame_idx] = float(confidence)

                collect(reverse=False)
                collect(reverse=True)

                # Fill any None entries with empty masks
                h, w = frames[0].shape[:2]
                for obj_id in all_masks:
                    for i in range(n_frames):
                        if all_masks[obj_id][i] is None:
                            all_masks[obj_id][i] = np.zeros(
                                (h, w), dtype=bool
                            )

            logger.info(
                f"  -> Propagated {n_objects} objects "
                f"across {n_frames} frames"
            )

            return {
                'masks': all_masks,
                'scores': all_scores,
                'num_frames': n_frames,
                'num_objects': n_objects
            }

        except Exception as e:
            logger.error(
                f"Video propagation failed: {e}", exc_info=True
            )
            return {'error': str(e)}

    def _handle_propagate_video_multi_seed(self, request):
        """Propagate objects seeded at several reference frames in one state.

        Object ids must be globally unique across seed frames.  All reference
        masks are installed before the two propagation passes, so SAM2 can use
        the complete set of conditioning frames without rebuilding video
        embeddings or rewriting the JPEG directory four times.
        """
        if self.sam2_video_predictor is None:
            return {'error': 'SAM2 Video Predictor not loaded'}

        frames = request['frames']
        raw_seeds = request.get('init_masks_by_frame', {})
        seeds = {
            int(frame_idx): {
                int(obj_id): np.asarray(mask).astype(bool)
                for obj_id, mask in frame_masks.items()
            }
            for frame_idx, frame_masks in raw_seeds.items()
        }
        seeds = {
            frame_idx: frame_masks
            for frame_idx, frame_masks in seeds.items()
            if 0 <= frame_idx < len(frames) and frame_masks
        }
        if not seeds:
            return {'error': 'No valid seed masks supplied'}

        object_ids = sorted({
            obj_id
            for frame_masks in seeds.values()
            for obj_id in frame_masks
        })
        n_frames = len(frames)
        first_seed = min(seeds)
        last_seed = max(seeds)
        logger.info(
            "[propagate_video_masks_multi_seed] %d frames, %d objects, seeds=%s",
            n_frames,
            len(object_ids),
            sorted(seeds),
        )

        state = None
        try:
            with self._lock, torch.inference_mode(), tempfile.TemporaryDirectory(
                    prefix='sam2-video-') as video_dir:
                for frame_idx, frame in enumerate(frames):
                    Image.fromarray(np.asarray(frame).astype(np.uint8)).save(
                        os.path.join(video_dir, f'{frame_idx:06d}.jpg'),
                        quality=95,
                    )
                state = self.sam2_video_predictor.init_state(
                    video_path=video_dir,
                    offload_video_to_cpu=True,
                )
                for frame_idx in sorted(seeds):
                    for obj_id, mask in seeds[frame_idx].items():
                        self.sam2_video_predictor.add_new_mask(
                            inference_state=state,
                            frame_idx=frame_idx,
                            obj_id=obj_id,
                            mask=mask,
                        )

                all_masks = {
                    obj_id: [None] * n_frames for obj_id in object_ids
                }
                all_scores = {
                    obj_id: [0.0] * n_frames for obj_id in object_ids
                }

                def collect(start_frame_idx, reverse):
                    iterator = self.sam2_video_predictor.propagate_in_video(
                        state,
                        start_frame_idx=start_frame_idx,
                        reverse=reverse,
                    )
                    for frame_idx, ids_out, masks_out in iterator:
                        for obj_id, mask_logits in zip(ids_out, masks_out):
                            obj_id = int(obj_id)
                            if obj_id not in all_masks:
                                continue
                            logits = mask_logits.squeeze(0)
                            binary = logits > 0.0
                            all_masks[obj_id][frame_idx] = (
                                binary.detach().cpu().numpy()
                            )
                            if bool(binary.any()):
                                confidence = torch.sigmoid(
                                    logits[binary]
                                ).mean()
                                all_scores[obj_id][frame_idx] = float(confidence)

                collect(first_seed, reverse=False)
                collect(last_seed, reverse=True)

                # Conditioning masks are identity anchors and always win over
                # propagated predictions at their exact reference frame.
                for frame_idx, frame_masks in seeds.items():
                    for obj_id, mask in frame_masks.items():
                        all_masks[obj_id][frame_idx] = mask
                        all_scores[obj_id][frame_idx] = 1.0

                h, w = frames[0].shape[:2]
                for obj_id in object_ids:
                    for frame_idx in range(n_frames):
                        if all_masks[obj_id][frame_idx] is None:
                            all_masks[obj_id][frame_idx] = np.zeros(
                                (h, w),
                                dtype=bool,
                            )

                if hasattr(self.sam2_video_predictor, 'reset_state'):
                    self.sam2_video_predictor.reset_state(state)
                state = None

            return {
                'masks': all_masks,
                'scores': all_scores,
                'num_frames': n_frames,
                'num_objects': len(object_ids),
                'seed_frame_indices': sorted(seeds),
            }
        except Exception as exc:
            logger.error(
                "Multi-seed video propagation failed: %s",
                exc,
                exc_info=True,
            )
            return {'error': str(exc)}
        finally:
            if state is not None and hasattr(
                self.sam2_video_predictor, 'reset_state'
            ):
                try:
                    self.sam2_video_predictor.reset_state(state)
                except Exception:
                    pass

    def handle_client(self, conn, addr):
        """处理客户端连接"""
        logger.info(f"Client connected: {addr}")

        try:
            while True:
                # 接收请求
                request = self.recv_message(conn)
                if request is None:
                    logger.info(f"Client disconnected: {addr}")
                    break

                # 处理请求
                with self.request_lock:
                    response = self.process_request(request)

                # 发送响应
                self.send_message(conn, response)

        except Exception as e:
            logger.error(f"Error handling client {addr}: {e}", exc_info=True)
        finally:
            conn.close()

    @staticmethod
    def _prepare_socket_path(socket_path, takeover_wait_s=0.0):
        """Remove stale sockets or wait for a validated listener to exit."""
        if not os.path.exists(socket_path):
            return
        existing_stat = os.stat(socket_path)
        if not stat.S_ISSOCK(existing_stat.st_mode):
            raise RuntimeError(
                f"refusing to replace non-socket path: {socket_path}"
            )

        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(1.0)
        try:
            probe.connect(socket_path)
        except ConnectionRefusedError:
            try:
                os.remove(socket_path)
            except FileNotFoundError:
                pass
            return
        except OSError as exc:
            raise RuntimeError(
                f"cannot safely replace existing socket {socket_path}: {exc}"
            ) from exc
        finally:
            probe.close()

        wait_s = max(0.0, float(takeover_wait_s))
        if wait_s == 0.0:
            raise RuntimeError(
                f"socket already has a live listener: {socket_path}"
            )

        identity = (existing_stat.st_dev, existing_stat.st_ino)
        deadline = time.monotonic() + wait_s
        logger.info(
            "Socket %s is live; waiting up to %.1fs for a safe takeover",
            socket_path,
            wait_s,
        )
        while time.monotonic() < deadline:
            try:
                current_stat = os.stat(socket_path)
            except FileNotFoundError:
                return
            if (current_stat.st_dev, current_stat.st_ino) != identity:
                raise RuntimeError(
                    f"socket listener changed while waiting: {socket_path}"
                )
            time.sleep(0.05)
        raise TimeoutError(
            f"live socket did not exit within {wait_s:.1f}s: {socket_path}"
        )

    def run_unix_socket(self, socket_path, takeover_wait_s=0.0):
        """运行Unix Socket服务"""
        self._prepare_socket_path(socket_path, takeover_wait_s)

        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(socket_path)
        os.chmod(socket_path, 0o600)
        bound_stat = os.stat(socket_path)
        bound_identity = (bound_stat.st_dev, bound_stat.st_ino)
        server.listen(128)

        logger.info("=" * 60)
        logger.info(f"Unix Socket Server listening on: {socket_path}")
        logger.info("=" * 60)

        try:
            while True:
                conn, addr = server.accept()
                conn.settimeout(self.client_timeout_s)
                # 使用线程处理客户端，支持并发
                client_thread = threading.Thread(
                    target=self.handle_client,
                    args=(conn, addr),
                    daemon=True
                )
                client_thread.start()
        except KeyboardInterrupt:
            logger.info("\nShutting down...")
        finally:
            server.close()
            # A rolling restart may replace this path with a new listener.
            # Only unlink the filesystem entry that this process originally
            # bound; never remove a healthy replacement service's socket.
            try:
                current_stat = os.stat(socket_path)
            except FileNotFoundError:
                current_stat = None
            if current_stat is not None and (
                current_stat.st_dev,
                current_stat.st_ino,
            ) == bound_identity:
                os.remove(socket_path)

    def run_tcp_socket(self, port, host='0.0.0.0'):
        """运行TCP Socket服务"""
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen(128)

        logger.info("=" * 60)
        logger.info(f"TCP Socket Server listening on: {host}:{port}")
        logger.info("=" * 60)

        try:
            while True:
                conn, addr = server.accept()
                conn.settimeout(self.client_timeout_s)
                # 使用线程处理客户端，支持并发
                client_thread = threading.Thread(
                    target=self.handle_client,
                    args=(conn, addr),
                    daemon=True
                )
                client_thread.start()
        except KeyboardInterrupt:
            logger.info("\nShutting down...")
        finally:
            server.close()


def main():
    parser = argparse.ArgumentParser(description='Grounded SAM2 Socket Service (HuggingFace)')
    parser.add_argument('--socket-path', type=str, default='/tmp/gsam2_hf.sock',
                       help='Unix socket path')
    parser.add_argument('--port', type=int, default=None,
                       help='TCP port (if not using Unix socket)')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                       help='TCP host')
    parser.add_argument(
        '--socket-takeover-wait-s',
        type=float,
        default=0.0,
        help=(
            'Wait for an existing healthy Unix socket listener to exit '
            'instead of stealing its path (for rolling restarts)'
        ),
    )
    parser.add_argument(
        '--client-timeout-s',
        type=float,
        default=900.0,
        help='Socket I/O timeout for connected clients',
    )
    parser.add_argument('--gpu', type=int, default=1, help='GPU device ID')
    parser.add_argument('--grounding-host', type=str, default='localhost',
                       help='HuggingFace GroundingDINO service host')
    parser.add_argument('--grounding-port', type=int, default=5053,
                       help='HuggingFace GroundingDINO service port')

    # SAM 2 model paths
    parser.add_argument('--sam2-config', type=str,
                       default='configs/sam2.1/sam2.1_hiera_l.yaml',
                       help='SAM 2 config path (relative to sam2 package)')
    parser.add_argument('--sam2-checkpoint', type=str,
                       default='weights/sam2.1-hiera-large/sam2.1_hiera_large.pt',
                       help='SAM 2 checkpoint path')
    parser.add_argument('--enable-video', action='store_true', default=False,
                       help='Enable SAM2 Video Predictor for mask propagation')

    args = parser.parse_args()

    # 设置GPU
    if torch.cuda.is_available():
        device = f'cuda:{args.gpu}'
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        logger.info(f"Using GPU: {args.gpu}")
    else:
        device = 'cpu'
        logger.warning("CUDA not available, using CPU")

    # GroundingDINO服务URL
    grounding_url = f"http://{args.grounding_host}:{args.grounding_port}"
    logger.info(f"GroundingDINO Service: {grounding_url}")

    # 检查GroundingDINO服务
    try:
        response = requests.get(f"{grounding_url}/health", timeout=5)
        if response.status_code == 200:
            logger.info("✓ GroundingDINO service is available")
        else:
            logger.warning(f"⚠ GroundingDINO service returned status {response.status_code}")
    except Exception as e:
        logger.error(f"✗ Cannot connect to GroundingDINO service: {e}")
        logger.error("Please start the HuggingFace GroundingDINO service first!")
        return 1

    # 加载SAM2模型
    logger.info("=" * 60)
    logger.info("Loading SAM 2.1 Model")
    logger.info("=" * 60)
    logger.info(f"Config: {args.sam2_config}")
    logger.info(f"Checkpoint: {args.sam2_checkpoint}")
    logger.info(f"Device: {device}")

    sam2_model = build_sam2(args.sam2_config, args.sam2_checkpoint, device=device)
    sam2_predictor = SAM2ImagePredictor(sam2_model)

    logger.info("✓ SAM 2.1 Image Predictor loaded successfully")

    # Load Video Predictor (optional)
    sam2_video_predictor = None
    if args.enable_video:
        logger.info("Loading SAM 2.1 Video Predictor...")
        try:
            sam2_video_predictor = build_sam2_video_predictor(
                args.sam2_config,
                args.sam2_checkpoint,
                device=device,
            )
            logger.info("✓ SAM 2.1 Video Predictor loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load Video Predictor: {e}")
            logger.warning("Video mask propagation will not be available")

    logger.info("=" * 60)

    # 创建服务器
    server = GroundedSAM2SocketServer(
        sam2_predictor=sam2_predictor,
        grounding_url=grounding_url,
        device=device,
        sam2_video_predictor=sam2_video_predictor,
        client_timeout_s=args.client_timeout_s,
    )

    # 启动服务
    if args.port is None:
        # Unix Socket
        server.run_unix_socket(
            args.socket_path,
            takeover_wait_s=args.socket_takeover_wait_s,
        )
    else:
        # TCP Socket
        server.run_tcp_socket(args.port, args.host)


if __name__ == '__main__':
    main()
