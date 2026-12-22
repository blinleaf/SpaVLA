"""
全局ID管理模块 (Global ID Manager)

核心功能：
1. 维护全局物体表（3D Kalman Filter跟踪）
2. 跨时间数据关联（3D近邻 + 外观验证）
3. 输出local_track_id → global_id映射

Pipeline:
  跨视角匹配 → 3D观测 → 数据关联 → 更新Kalman Filter → global_id

设计要点：
- 每个global object维护3D位置（Kalman状态）
- 外观原型（滑动平均embedding）
- 处理物体出现/消失/重现

Reference:
- SORT: Simple Online and Realtime Tracking
- Pipeline doc: annotation_pipeline_obj_refer.md
"""

import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import logging
from collections import deque


@dataclass
class GlobalObject:
    """全局物体"""
    global_id: int  # 全局唯一ID
    position_3d: np.ndarray  # (3,) 当前3D位置
    velocity_3d: np.ndarray  # (3,) 速度（用于Kalman预测）

    # Kalman Filter状态
    state: np.ndarray  # (6,) [x, y, z, vx, vy, vz]
    covariance: np.ndarray  # (6, 6) 协方差矩阵

    # 跟踪信息
    last_seen_frame: int  # 最后看到的帧
    num_updates: int  # 更新次数
    confidence: float  # 置信度

    # 外观原型（可选）
    appearance_proto: Optional[np.ndarray] = None  # (D,) embedding原型
    seen_in_views: Dict[str, int] = field(default_factory=dict)  # {cam_id: last_seen_frame}


@dataclass
class IDAssignment:
    """ID分配结果"""
    frame_id: int
    assignments: Dict[Tuple[str, int], int]  # {(cam_id, local_id): global_id}

    def get_global_id(self, cam_id: str, local_id: int) -> Optional[int]:
        """查询global_id"""
        return self.assignments.get((cam_id, local_id))


class GlobalIDManager:
    """
    全局ID管理器

    使用3D Kalman Filter跟踪全局物体
    """

    def __init__(
        self,
        association_threshold: float = 0.10,  # 3D关联距离阈值（米）
        max_age: int = 30,  # 最大消失帧数
        min_hits: int = 3,  # 确认新物体的最小观测数
        process_noise: float = 0.01,  # 过程噪声
        measurement_noise: float = 0.05,  # 测量噪声
        logger: Optional[logging.Logger] = None
    ):
        """
        Args:
            association_threshold: 3D关联距离阈值
            max_age: 物体消失后保留的最大帧数
            min_hits: 确认为稳定物体的最小观测数
            process_noise: Kalman过程噪声
            measurement_noise: Kalman测量噪声
            logger: Logger实例
        """
        self.association_threshold = association_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.logger = logger or logging.getLogger(__name__)

        # 全局物体列表
        self.global_objects: Dict[int, GlobalObject] = {}
        self.next_global_id = 0

        # 当前帧
        self.current_frame = 0

    def _create_global_object(
        self,
        position_3d: np.ndarray,
        frame_id: int
    ) -> GlobalObject:
        """创建新的全局物体"""
        global_id = self.next_global_id
        self.next_global_id += 1

        # 初始化Kalman状态 [x, y, z, vx, vy, vz]
        state = np.zeros(6)
        state[:3] = position_3d
        state[3:] = 0.0  # 初始速度为0

        # 初始化协方差
        covariance = np.eye(6) * self.measurement_noise

        obj = GlobalObject(
            global_id=global_id,
            position_3d=position_3d.copy(),
            velocity_3d=np.zeros(3),
            state=state,
            covariance=covariance,
            last_seen_frame=frame_id,
            num_updates=1,
            confidence=0.5
        )

        self.logger.debug(f"Created global_id={global_id} at {position_3d}")

        return obj

    def _predict_kalman(self, obj: GlobalObject, dt: float = 1.0):
        """
        Kalman Filter预测步

        状态转移: x_{k+1} = F * x_k
        F = [I_3, dt*I_3]
            [0,   I_3    ]
        """
        # 状态转移矩阵
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)

        # 预测状态
        obj.state = F @ obj.state

        # 过程噪声
        Q = np.eye(6) * self.process_noise
        Q[:3, :3] *= (dt ** 2)  # 位置噪声
        Q[3:, 3:] *= dt          # 速度噪声

        # 预测协方差
        obj.covariance = F @ obj.covariance @ F.T + Q

        # 更新位置和速度
        obj.position_3d = obj.state[:3]
        obj.velocity_3d = obj.state[3:]

    def _update_kalman(self, obj: GlobalObject, measurement: np.ndarray):
        """
        Kalman Filter更新步

        观测: z = H * x + v
        H = [I_3, 0]（只观测位置）
        """
        # 观测矩阵
        H = np.zeros((3, 6))
        H[:3, :3] = np.eye(3)

        # 观测噪声
        R = np.eye(3) * self.measurement_noise

        # 新息 (innovation)
        z = measurement
        y = z - H @ obj.state

        # 新息协方差
        S = H @ obj.covariance @ H.T + R

        # Kalman增益
        K = obj.covariance @ H.T @ np.linalg.inv(S)

        # 更新状态
        obj.state = obj.state + K @ y

        # 更新协方差
        I = np.eye(6)
        obj.covariance = (I - K @ H) @ obj.covariance

        # 更新位置和速度
        obj.position_3d = obj.state[:3]
        obj.velocity_3d = obj.state[3:]

    def _associate_observations(
        self,
        observations: List[np.ndarray],  # 3D观测点列表
        frame_id: int
    ) -> Tuple[List[Tuple[int, int]], List[int]]:
        """
        数据关联：将观测分配给已有物体

        使用3D欧氏距离 + 贪心匹配

        Returns:
            assignments: List[(obs_idx, global_id)]
            unassigned_obs: List[obs_idx]
        """
        if not observations:
            return [], []

        # 预测所有物体
        dt = frame_id - self.current_frame
        for obj in self.global_objects.values():
            self._predict_kalman(obj, dt)

        # 计算距离矩阵
        n_obs = len(observations)
        active_ids = [gid for gid, obj in self.global_objects.items()
                     if (frame_id - obj.last_seen_frame) <= self.max_age]

        if not active_ids:
            # 没有活跃物体，所有观测都是新的
            return [], list(range(n_obs))

        n_objs = len(active_ids)
        dist_matrix = np.full((n_obs, n_objs), fill_value=float('inf'))

        for i, obs in enumerate(observations):
            for j, gid in enumerate(active_ids):
                obj = self.global_objects[gid]
                dist = np.linalg.norm(obs - obj.position_3d)
                dist_matrix[i, j] = dist

        # 贪心匹配（最小距离优先）
        assignments = []
        unassigned_obs = list(range(n_obs))
        assigned_objs = set()

        while True:
            # 找最小距离
            min_dist = dist_matrix.min()

            if min_dist > self.association_threshold:
                break  # 所有剩余距离都太大

            obs_idx, obj_idx = np.unravel_index(dist_matrix.argmin(), dist_matrix.shape)
            gid = active_ids[obj_idx]

            # 分配
            assignments.append((obs_idx, gid))
            unassigned_obs.remove(obs_idx)
            assigned_objs.add(obj_idx)

            # 标记该obs和obj为已分配
            dist_matrix[obs_idx, :] = float('inf')
            dist_matrix[:, obj_idx] = float('inf')

        return assignments, unassigned_obs

    def update(
        self,
        observations_3d: List[np.ndarray],  # 3D观测点列表
        observation_meta: List[Dict],  # 观测元数据 [{cam_id, local_id, ...}]
        frame_id: int
    ) -> IDAssignment:
        """
        更新全局ID管理器

        Pipeline:
        1. 数据关联（观测 → 已有物体）
        2. 更新Kalman Filter
        3. 创建新物体（未分配的观测）
        4. 删除长时间未见的物体

        Args:
            observations_3d: 3D观测点列表
            observation_meta: 观测元数据列表
            frame_id: 当前帧ID

        Returns:
            IDAssignment对象
        """
        self.current_frame = frame_id

        # 1. 数据关联
        assignments, unassigned_obs = self._associate_observations(
            observations_3d, frame_id
        )

        # 2. 更新已匹配的物体
        result_assignments = {}

        for obs_idx, gid in assignments:
            obs = observations_3d[obs_idx]
            meta = observation_meta[obs_idx]

            obj = self.global_objects[gid]

            # Kalman更新
            self._update_kalman(obj, obs)

            # 更新跟踪信息
            obj.last_seen_frame = frame_id
            obj.num_updates += 1
            obj.confidence = min(1.0, obj.confidence + 0.1)

            # 记录在哪个视角看到
            cam_id = meta.get('cam_id')
            if cam_id:
                obj.seen_in_views[cam_id] = frame_id

            # 记录分配
            local_id = meta.get('local_id')
            if cam_id and local_id is not None:
                result_assignments[(cam_id, local_id)] = gid

        # 3. 创建新物体
        for obs_idx in unassigned_obs:
            obs = observations_3d[obs_idx]
            meta = observation_meta[obs_idx]

            new_obj = self._create_global_object(obs, frame_id)
            self.global_objects[new_obj.global_id] = new_obj

            # 记录分配
            cam_id = meta.get('cam_id')
            local_id = meta.get('local_id')
            if cam_id and local_id is not None:
                result_assignments[(cam_id, local_id)] = new_obj.global_id

        # 4. 删除长时间未见的物体
        to_delete = []
        for gid, obj in self.global_objects.items():
            age = frame_id - obj.last_seen_frame

            if age > self.max_age:
                # 只删除未确认的物体
                if obj.num_updates < self.min_hits:
                    to_delete.append(gid)
                    self.logger.debug(f"Deleting tentative global_id={gid} (age={age})")

        for gid in to_delete:
            del self.global_objects[gid]

        # 统计
        active_count = sum(1 for obj in self.global_objects.values()
                          if (frame_id - obj.last_seen_frame) <= 1)
        self.logger.debug(f"Frame {frame_id}: {active_count} active, "
                         f"{len(self.global_objects)} total global objects")

        return IDAssignment(
            frame_id=frame_id,
            assignments=result_assignments
        )

    def get_confirmed_objects(self) -> List[GlobalObject]:
        """获取已确认的全局物体（hits >= min_hits）"""
        return [obj for obj in self.global_objects.values()
                if obj.num_updates >= self.min_hits]

    def get_object(self, global_id: int) -> Optional[GlobalObject]:
        """查询全局物体"""
        return self.global_objects.get(global_id)
