"""
跨视角物体匹配模块 (Cross-View Object Matching)

核心功能：
1. 极线约束筛选候选匹配
2. 三角化验证（重投影误差）
3. Label一致性检查
4. 外观相似度验证（可选，用CLIP/SigLIP2）

Pipeline:
  多相机masks → 提取质心 → 极线筛选 → 三角化验证 → Label检查 → 外观验证 → 跨视角匹配对

高效设计：
- 只用mask质心（不是整个点云）
- 缓存fundamental matrix计算
- 批量化几何验证

Reference:
- Hartley & Zisserman: Multiple View Geometry
- Pipeline doc: annotation_pipeline_obj_refer.md
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Callable
from dataclasses import dataclass, field
import logging


@dataclass
class ViewObject:
    """单个视角的物体观测"""
    camera_id: str  # 相机ID
    object_id: int  # 该相机内的local track id
    centroid_2d: np.ndarray  # (2,) 质心像素坐标 [u, v]
    bbox: np.ndarray  # (4,) [x1, y1, x2, y2]
    confidence: float  # 检测置信度
    label: str = ""  # 检测标签（用于label一致性检查）
    mask: Optional[np.ndarray] = None  # (H, W) 可选，用于外观embedding
    crop: Optional[np.ndarray] = None  # (h, w, 3) 裁剪的图像区域


@dataclass
class ViewMatch:
    """跨视角匹配对"""
    obj_a: ViewObject  # 相机A的物体
    obj_b: ViewObject  # 相机B的物体
    point_3d: np.ndarray  # (3,) 三角化的3D点
    reproj_error: float  # 重投影误差（像素）
    epi_distance: float  # 极线距离（像素）
    confidence: float  # 匹配置信度
    label_match: bool = True  # Label是否一致
    appearance_sim: float = 1.0  # 外观相似度 (0-1)


@dataclass
class MatchResult:
    """单帧跨视角匹配结果"""
    frame_id: int
    matches: List[ViewMatch]  # 匹配对列表

    def get_match(self, cam_a: str, obj_a_id: int) -> Optional[ViewMatch]:
        """查找特定物体的匹配"""
        for match in self.matches:
            if match.obj_a.camera_id == cam_a and match.obj_a.object_id == obj_a_id:
                return match
        return None


class CrossViewMatcher:
    """
    跨视角物体匹配器

    使用极线几何约束 + Label一致性 + 外观相似度进行多相机物体匹配
    """

    def __init__(
        self,
        cameras: Dict[str, Dict],  # {cam_id: {'K': (3,3), 'R': (3,3), 't': (3,)}}
        epi_threshold: float = 5.0,  # 极线距离阈值（像素）
        reproj_threshold: float = 8.0,  # 重投影误差阈值（像素）
        label_weight: float = 0.3,  # Label不一致时的惩罚系数
        appearance_threshold: float = 0.0,  # 外观相似度阈值（0禁用）
        appearance_weight: float = 0.2,  # 外观相似度权重
        appearance_fn: Optional[Callable] = None,  # 外观相似度函数
        logger: Optional[logging.Logger] = None
    ):
        """
        Args:
            cameras: 相机参数字典
            epi_threshold: 极线距离阈值
            reproj_threshold: 重投影误差阈值
            label_weight: Label不一致时的惩罚（cost += label_weight * max_cost）
            appearance_threshold: 外观相似度阈值，低于此值拒绝匹配（0禁用）
            appearance_weight: 外观相似度在cost中的权重
            appearance_fn: 外观相似度计算函数 (crop_a, crop_b) -> float (0-1)
            logger: Logger实例
        """
        self.cameras = cameras
        self.epi_threshold = epi_threshold
        self.reproj_threshold = reproj_threshold
        self.label_weight = label_weight
        self.appearance_threshold = appearance_threshold
        self.appearance_weight = appearance_weight
        self.appearance_fn = appearance_fn
        self.logger = logger or logging.getLogger(__name__)

        # 缓存fundamental matrices
        self.F_cache: Dict[Tuple[str, str], np.ndarray] = {}
        self._precompute_fundamental_matrices()

    def _precompute_fundamental_matrices(self):
        """预计算所有相机对的fundamental matrix"""
        cam_ids = list(self.cameras.keys())

        for i, cam_a in enumerate(cam_ids):
            for cam_b in cam_ids[i+1:]:
                F_ab = self._compute_fundamental_matrix(cam_a, cam_b)
                self.F_cache[(cam_a, cam_b)] = F_ab
                self.F_cache[(cam_b, cam_a)] = F_ab.T  # F_ba = F_ab^T

        self.logger.info(f"Precomputed {len(self.F_cache)} fundamental matrices")

    def _compute_fundamental_matrix(self, cam_a: str, cam_b: str) -> np.ndarray:
        """
        计算两相机间的fundamental matrix

        F = K_b^-T * [t]_x * R * K_a^-1

        其中 R, t 是从相机a到相机b的变换
        """
        K_a = self.cameras[cam_a]['K']
        K_b = self.cameras[cam_b]['K']
        R_a = self.cameras[cam_a]['R']
        R_b = self.cameras[cam_b]['R']
        t_a = self.cameras[cam_a]['t']
        t_b = self.cameras[cam_b]['t']

        # 计算相对位姿 (从a到b)
        R_ab = R_b @ R_a.T
        t_ab = t_b - R_ab @ t_a

        # Skew-symmetric matrix [t]_x
        t_skew = np.array([
            [0, -t_ab[2], t_ab[1]],
            [t_ab[2], 0, -t_ab[0]],
            [-t_ab[1], t_ab[0], 0]
        ])

        # Essential matrix: E = [t]_x * R
        E = t_skew @ R_ab

        # Fundamental matrix: F = K_b^-T * E * K_a^-1
        F = np.linalg.inv(K_b).T @ E @ np.linalg.inv(K_a)

        return F

    def _epipolar_distance(self, x_a: np.ndarray, x_b: np.ndarray, F: np.ndarray) -> float:
        """
        计算点x_b到极线l_b的距离

        极线: l_b = F * x_a
        距离: d = |x_b^T * F * x_a| / ||l_b[:2]||
        """
        x_a_hom = np.append(x_a, 1.0)  # [u, v, 1]
        x_b_hom = np.append(x_b, 1.0)

        # 极线: l = F * x_a
        l = F @ x_a_hom

        # 点到极线距离
        numerator = abs(x_b_hom.T @ F @ x_a_hom)
        denominator = np.sqrt(l[0]**2 + l[1]**2)

        if denominator < 1e-6:
            return float('inf')

        return numerator / denominator

    def triangulate_point(
        self,
        x_a: np.ndarray,  # (2,) 相机a的像素坐标
        x_b: np.ndarray,  # (2,) 相机b的像素坐标
        cam_a: str,
        cam_b: str
    ) -> Tuple[np.ndarray, float]:
        """
        三角化两个视角的对应点

        使用DLT (Direct Linear Transformation)

        Returns:
            X: (3,) 世界坐标系3D点
            reproj_error: 重投影误差（像素）
        """
        K_a = self.cameras[cam_a]['K']
        K_b = self.cameras[cam_b]['K']
        R_a = self.cameras[cam_a]['R']
        R_b = self.cameras[cam_b]['R']
        t_a = self.cameras[cam_a]['t']
        t_b = self.cameras[cam_b]['t']

        # 投影矩阵 P = K [R|t]
        P_a = K_a @ np.hstack([R_a, t_a.reshape(-1, 1)])
        P_b = K_b @ np.hstack([R_b, t_b.reshape(-1, 1)])

        # DLT矩阵
        A = np.zeros((4, 4))
        x_a_hom = np.append(x_a, 1.0)
        x_b_hom = np.append(x_b, 1.0)

        A[0] = x_a_hom[0] * P_a[2] - P_a[0]
        A[1] = x_a_hom[1] * P_a[2] - P_a[1]
        A[2] = x_b_hom[0] * P_b[2] - P_b[0]
        A[3] = x_b_hom[1] * P_b[2] - P_b[1]

        # SVD求解
        _, _, Vt = np.linalg.svd(A)
        X_hom = Vt[-1]
        X = X_hom[:3] / X_hom[3]

        # 计算重投影误差
        X_hom_4 = np.append(X, 1.0)
        x_a_reproj = P_a @ X_hom_4
        x_a_reproj = x_a_reproj[:2] / x_a_reproj[2]
        x_b_reproj = P_b @ X_hom_4
        x_b_reproj = x_b_reproj[:2] / x_b_reproj[2]

        error_a = np.linalg.norm(x_a - x_a_reproj)
        error_b = np.linalg.norm(x_b - x_b_reproj)
        reproj_error = (error_a + error_b) / 2.0

        return X, reproj_error

    def _check_label_match(self, label_a: str, label_b: str) -> bool:
        """
        检查两个label是否匹配

        简单实现：检查是否相同或有包含关系
        """
        if not label_a or not label_b:
            return True  # 没有label时不惩罚

        label_a = label_a.lower().strip()
        label_b = label_b.lower().strip()

        if label_a == label_b:
            return True

        # 包含关系（如 "blue bottle" 和 "bottle"）
        if label_a in label_b or label_b in label_a:
            return True

        return False

    def _compute_appearance_similarity(
        self,
        obj_a: ViewObject,
        obj_b: ViewObject
    ) -> float:
        """
        计算两个物体的外观相似度

        Returns:
            相似度 (0-1)，如果没有appearance_fn则返回1.0
        """
        if self.appearance_fn is None:
            return 1.0

        if obj_a.crop is None or obj_b.crop is None:
            return 1.0  # 没有crop时不惩罚

        try:
            similarity = self.appearance_fn(obj_a.crop, obj_b.crop)
            return float(np.clip(similarity, 0.0, 1.0))
        except Exception as e:
            self.logger.warning(f"Appearance similarity failed: {e}")
            return 1.0

    def match_pair(
        self,
        objects_a: List[ViewObject],
        objects_b: List[ViewObject],
        cam_a: str,
        cam_b: str
    ) -> List[ViewMatch]:
        """
        匹配两个相机之间的物体

        Pipeline:
        1. 极线约束筛选候选
        2. 三角化验证（检测沿极线方向的误差）
        3. Label一致性检查
        4. 外观相似度验证（可选）
        5. 贪心匹配（最小cost）

        Args:
            objects_a: 相机a的物体列表
            objects_b: 相机b的物体列表
            cam_a: 相机a的ID
            cam_b: 相机b的ID

        Returns:
            matches: 匹配对列表
        """
        if not objects_a or not objects_b:
            return []

        F = self.F_cache.get((cam_a, cam_b))
        if F is None:
            self.logger.warning(f"No fundamental matrix for {cam_a} <-> {cam_b}")
            return []

        matches = []

        # 为每个物体a找候选匹配
        for obj_a in objects_a:
            x_a = obj_a.centroid_2d

            best_match = None
            best_cost = float('inf')

            for obj_b in objects_b:
                x_b = obj_b.centroid_2d

                # 1. 极线约束筛选
                epi_dist = self._epipolar_distance(x_a, x_b, F)

                if epi_dist > self.epi_threshold:
                    self.logger.debug(f"      Rejected: epi_dist={epi_dist:.1f}px > {self.epi_threshold}px")
                    continue  # 不满足极线约束

                # 2. 三角化验证（检测沿极线方向的误差）
                X_3d, reproj_err = self.triangulate_point(x_a, x_b, cam_a, cam_b)

                if reproj_err > self.reproj_threshold:
                    self.logger.debug(f"      Rejected: reproj_err={reproj_err:.1f}px > {self.reproj_threshold}px (epi_dist={epi_dist:.1f}px)")
                    continue  # 重投影误差太大

                # 3. Label一致性检查
                label_match = self._check_label_match(obj_a.label, obj_b.label)

                # 4. 外观相似度验证（可选）
                appearance_sim = 1.0
                if self.appearance_fn is not None:
                    appearance_sim = self._compute_appearance_similarity(obj_a, obj_b)
                    if self.appearance_threshold > 0 and appearance_sim < self.appearance_threshold:
                        self.logger.debug(f"      Rejected: appearance_sim={appearance_sim:.2f} < {self.appearance_threshold}")
                        continue

                # 5. 计算匹配代价
                # cost = 极线距离 + 重投影误差 + label惩罚 + 外观惩罚
                cost = epi_dist + reproj_err

                # Label不一致时增加惩罚
                if not label_match:
                    cost += self.label_weight * (self.epi_threshold + self.reproj_threshold)

                # 外观相似度越高，cost越低
                if self.appearance_fn is not None:
                    cost += self.appearance_weight * (1.0 - appearance_sim) * (self.epi_threshold + self.reproj_threshold)

                if cost < best_cost:
                    best_cost = cost
                    # 置信度：综合考虑几何和外观
                    base_confidence = 1.0 / (1.0 + epi_dist + reproj_err)
                    confidence = base_confidence * (0.7 + 0.3 * float(label_match)) * (0.5 + 0.5 * appearance_sim)

                    best_match = ViewMatch(
                        obj_a=obj_a,
                        obj_b=obj_b,
                        point_3d=X_3d,
                        reproj_error=reproj_err,
                        epi_distance=epi_dist,
                        confidence=confidence,
                        label_match=label_match,
                        appearance_sim=appearance_sim
                    )

            if best_match is not None:
                matches.append(best_match)

        return matches

    def match_frame(
        self,
        frame_objects: Dict[str, List[ViewObject]],  # {cam_id: [objects]}
        frame_id: int = 0
    ) -> MatchResult:
        """
        匹配单帧所有相机的物体

        对所有相机对做两两匹配，然后合并结果

        Args:
            frame_objects: 每个相机的物体列表
            frame_id: 帧ID

        Returns:
            MatchResult对象
        """
        all_matches = []

        cam_ids = list(frame_objects.keys())

        # 两两匹配
        for i, cam_a in enumerate(cam_ids):
            for cam_b in cam_ids[i+1:]:
                matches_ab = self.match_pair(
                    frame_objects[cam_a],
                    frame_objects[cam_b],
                    cam_a,
                    cam_b
                )

                all_matches.extend(matches_ab)

                if matches_ab:
                    self.logger.debug(f"  {cam_a} <-> {cam_b}: {len(matches_ab)} matches")

        return MatchResult(
            frame_id=frame_id,
            matches=all_matches
        )

    def backproject_centroid(
        self,
        centroid_2d: np.ndarray,  # (2,)
        depth: float,
        cam_id: str
    ) -> np.ndarray:
        """
        将2D质心 + 深度反投影到3D世界坐标

        用于单目+深度的场景

        Args:
            centroid_2d: 质心像素坐标
            depth: 深度值（米）
            cam_id: 相机ID

        Returns:
            X: (3,) 世界坐标系3D点
        """
        K = self.cameras[cam_id]['K']
        R = self.cameras[cam_id]['R']
        t = self.cameras[cam_id]['t']

        # 反投影到相机坐标系
        u, v = centroid_2d
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        x_cam = (u - cx) * depth / fx
        y_cam = (v - cy) * depth / fy
        z_cam = depth

        X_cam = np.array([x_cam, y_cam, z_cam])

        # 变换到世界坐标系
        # X_world = R^-1 * (X_cam - t) = R^T * (X_cam - t)
        X_world = R.T @ (X_cam - t)

        return X_world


def create_clip_appearance_fn(clip_client) -> Callable:
    """
    创建基于CLIP的外观相似度函数

    Args:
        clip_client: CLIPClient实例

    Returns:
        appearance_fn: (crop_a, crop_b) -> float
    """
    def appearance_fn(crop_a: np.ndarray, crop_b: np.ndarray) -> float:
        """计算两个crop的CLIP特征相似度"""
        try:
            # 使用batch_verify获取相似度矩阵
            # 将两个crop编码，计算它们与通用描述的相似度差异
            # 或者直接比较两个图像的特征

            # 方法：用一个通用prompt，比较两个crop对同一prompt的响应
            # 如果两个crop是同一物体，它们对相同描述的响应应该接近
            generic_prompts = ["an object", "a thing on the table"]

            # 获取相似度矩阵 (2 images x 2 texts)
            sim_matrix = clip_client.batch_verify(
                [crop_a, crop_b],
                generic_prompts,
                return_matrix=True
            )

            # 计算两个crop响应的相似度（余弦相似度的代理）
            # 如果两个crop响应相似，说明是同类物体
            response_a = sim_matrix[0]  # crop_a对各prompt的响应
            response_b = sim_matrix[1]  # crop_b对各prompt的响应

            # 归一化后计算余弦相似度
            response_a = response_a / (np.linalg.norm(response_a) + 1e-6)
            response_b = response_b / (np.linalg.norm(response_b) + 1e-6)
            similarity = float(np.dot(response_a, response_b))

            return max(0.0, similarity)

        except Exception as e:
            return 1.0  # 失败时不惩罚

    return appearance_fn


def create_siglip_appearance_fn(siglip_verifier) -> Callable:
    """
    创建基于SigLIP2的外观相似度函数

    使用SigLIPVerifier进行高效的图像特征提取和相似度计算。
    直接比较两个crop的图像特征余弦相似度。

    Args:
        siglip_verifier: SigLIPVerifier实例（来自siglip2_server/siglip_verifier.py）

    Returns:
        appearance_fn: (crop_a, crop_b) -> float
    """
    import torch

    def appearance_fn(crop_a: np.ndarray, crop_b: np.ndarray) -> float:
        """计算两个crop的SigLIP2图像特征余弦相似度"""
        try:
            # 预处理两个crop
            tensor_a = siglip_verifier._preprocess_image(crop_a)
            tensor_b = siglip_verifier._preprocess_image(crop_b)

            # 批量编码（更高效）
            tensors = torch.cat([tensor_a, tensor_b], dim=0)
            features = siglip_verifier._encode_image(tensors)  # (2, D), normalized

            # 计算余弦相似度
            similarity = (features[0] @ features[1]).item()

            # 余弦相似度范围是[-1, 1]，映射到[0, 1]
            return max(0.0, min(1.0, (similarity + 1) / 2))

        except Exception as e:
            return 1.0  # 失败时不惩罚

    return appearance_fn


def create_siglip_batch_appearance_fn(siglip_verifier) -> Callable:
    """
    创建基于SigLIP2的批量外观相似度函数

    一次性计算多对crop的相似度，比逐对计算更高效。

    Args:
        siglip_verifier: SigLIPVerifier实例

    Returns:
        batch_appearance_fn: (crops_a: List[np.ndarray], crops_b: List[np.ndarray]) -> List[float]
    """
    import torch

    def batch_appearance_fn(crops_a: List[np.ndarray], crops_b: List[np.ndarray]) -> List[float]:
        """批量计算多对crop的SigLIP2相似度"""
        if not crops_a or not crops_b:
            return []

        if len(crops_a) != len(crops_b):
            raise ValueError(f"len(crops_a)={len(crops_a)} != len(crops_b)={len(crops_b)}")

        try:
            # 批量预处理所有crop
            all_crops = crops_a + crops_b
            tensors = torch.cat([siglip_verifier._preprocess_image(c) for c in all_crops], dim=0)

            # 一次性编码所有
            features = siglip_verifier._encode_image(tensors)  # (2*N, D), normalized

            n = len(crops_a)
            features_a = features[:n]  # 前一半
            features_b = features[n:]  # 后一半

            # 计算对角线相似度（每对的相似度）
            similarities = (features_a * features_b).sum(dim=1).cpu().numpy()

            # 映射到[0, 1]
            return [max(0.0, min(1.0, (s + 1) / 2)) for s in similarities]

        except Exception as e:
            return [1.0] * len(crops_a)  # 失败时不惩罚

    return batch_appearance_fn
