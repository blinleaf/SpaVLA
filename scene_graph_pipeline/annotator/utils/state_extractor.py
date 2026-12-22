"""
State提取工具
从不同数据集的state中提取EEF位置和姿态

支持的数据集：
- Bridge (WidowX): state[0:3]=xyz, state[3:6]=euler(roll,pitch,yaw)
- Fractal (Google Robot): state[0:3]=xyz, state[3:7]=quat(xyzw)
- DROID RLDS: observation['cartesian_position'] / ['gripper_position']
- DROID 7.5fps LeRobot: the same 8-D xyz + Euler + pad + gripper
  convention as the converted source table

Usage:
    from annotator.utils.state_extractor import extract_eef_data

    # Bridge
    eef_pos, eef_quat = extract_eef_data(states, dataset='bridge')

    # Fractal
    eef_pos, eef_quat = extract_eef_data(states, dataset='fractal')
"""

from dataclasses import dataclass
import numpy as np
from typing import Dict, Tuple
from scipy.spatial.transform import Rotation as R


def extract_bridge_eef_data(states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    提取Bridge (WidowX)的EEF数据

    State格式 (8维):
    [0-2]: x, y, z (米制)
    [3-5]: roll, pitch, yaw (欧拉角，弧度)
    [6]:   pad (未使用)
    [7]:   gripper

    Args:
        states: (T, 8) state数组

    Returns:
        eef_positions: (T, 3) EEF位置（米制）
        eef_quaternions: (T, 4) EEF姿态（四元数 wxyz格式）
    """
    if states.shape[1] != 8:
        raise ValueError(f"Bridge state should have 8 dimensions, got {states.shape[1]}")

    # 提取位置
    eef_positions = states[:, 0:3].copy()  # (T, 3)

    # 提取欧拉角并转换为四元数
    euler_angles = states[:, 3:6]  # (T, 3) roll, pitch, yaw
    T = len(euler_angles)

    eef_quaternions = np.zeros((T, 4))
    for i in range(T):
        # scipy的from_euler使用'xyz'顺序（roll, pitch, yaw）
        r = R.from_euler('xyz', euler_angles[i])
        quat_xyzw = r.as_quat()  # scipy返回xyzw格式

        # 转换为wxyz格式（我们的camera_calibrator使用的格式）
        eef_quaternions[i] = np.array([
            quat_xyzw[3],  # w
            quat_xyzw[0],  # x
            quat_xyzw[1],  # y
            quat_xyzw[2]   # z
        ])

    return eef_positions, eef_quaternions


def extract_fractal_eef_data(states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    提取Fractal (Google Robot)的EEF数据

    State格式 (8维):
    [0-2]: x, y, z (米制)
    [3-6]: rx, ry, rz, rw (四元数 xyzw格式)
    [7]:   gripper

    Args:
        states: (T, 8) state数组

    Returns:
        eef_positions: (T, 3) EEF位置（米制）
        eef_quaternions: (T, 4) EEF姿态（四元数 wxyz格式）
    """
    if states.shape[1] != 8:
        raise ValueError(f"Fractal state should have 8 dimensions, got {states.shape[1]}")

    # 提取位置
    eef_positions = states[:, 0:3].copy()  # (T, 3)

    # 提取四元数并转换格式（xyzw → wxyz）
    quat_xyzw = states[:, 3:7]  # (T, 4)
    eef_quaternions = np.column_stack([
        quat_xyzw[:, 3],  # w
        quat_xyzw[:, 0],  # x
        quat_xyzw[:, 1],  # y
        quat_xyzw[:, 2]   # z
    ])

    return eef_positions, eef_quaternions


def extract_droid_eef_data(
    observations: dict,
    use_quaternion: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """
    提取DROID的EEF数据

    Args:
        observations: RLDS observation字典，包含:
            - 'cartesian_position': (T, 3 or 6) 笛卡尔坐标
            - 'gripper_position': (T, 7) [xyz, quat_wxyz]
        use_quaternion: 是否使用gripper_position中的四元数

    Returns:
        eef_positions: (T, 3) EEF位置（米制）
        eef_quaternions: (T, 4) EEF姿态（四元数 wxyz格式）
    """
    # DROID的cartesian_position通常是(x,y,z)或(x,y,z,rx,ry,rz)
    cartesian_pos = observations['cartesian_position']

    if len(cartesian_pos.shape) == 1:
        # 单帧
        eef_positions = cartesian_pos[:3].reshape(1, 3)
    else:
        # 多帧
        eef_positions = cartesian_pos[:, :3]

    # 提取四元数
    if use_quaternion and 'gripper_position' in observations:
        gripper_pos = observations['gripper_position']
        if len(gripper_pos.shape) == 1:
            # 单帧：[x,y,z,qw,qx,qy,qz]
            eef_quaternions = gripper_pos[3:7].reshape(1, 4)
        else:
            # 多帧
            eef_quaternions = gripper_pos[:, 3:7]  # 已经是wxyz格式
    else:
        # 无四元数，使用单位四元数
        T = len(eef_positions)
        eef_quaternions = np.tile([1, 0, 0, 0], (T, 1))

    return eef_positions, eef_quaternions


def extract_eef_data(
    data,
    dataset: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    统一接口：从不同数据集提取EEF数据

    Args:
        data: state数组或observation字典
        dataset: 'bridge', 'fractal', 或 'droid'

    Returns:
        eef_positions: (T, 3)
        eef_quaternions: (T, 4) wxyz格式
    """
    dataset = dataset.lower()

    if dataset == 'bridge':
        return extract_bridge_eef_data(data)
    elif dataset == 'fractal':
        return extract_fractal_eef_data(data)
    elif dataset == 'droid':
        # The production DROID annotation dataset is the local 7.5fps
        # LeRobot conversion.  Its state is an 8-D ndarray
        # [x,y,z,roll,pitch,yaw,pad,gripper].  Keep support for the historical
        # RLDS observation dictionary for diagnostics.
        if isinstance(data, dict):
            return extract_droid_eef_data(data)
        return extract_bridge_eef_data(np.asarray(data))
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


@dataclass(frozen=True)
class CanonicalGripperState:
    """Dataset-independent gripper state for one trajectory.

    ``raw`` always preserves the dataset value.  Consumers that reason about
    geometry must use ``open_fraction`` or ``closed_fraction`` explicitly;
    this prevents Fractal's closedness signal from being mistaken for the
    Bridge opening signal.
    """

    raw: np.ndarray
    open_fraction: np.ndarray
    closed_fraction: np.ndarray
    semantics: str

    def provenance(self) -> Dict[str, str]:
        return {
            "raw_semantics": self.semantics,
            "canonical_open_fraction": "0=closed,1=open",
            "canonical_closed_fraction": "0=open,1=closed",
        }


def normalize_gripper_states(
    states: np.ndarray,
    dataset: str,
) -> CanonicalGripperState:
    """Normalize raw gripper values without losing their source semantics."""
    values = np.asarray(states, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] < 8:
        raise ValueError(
            f"{dataset} state must have at least 8 dimensions, got "
            f"{values.shape}"
        )
    return normalize_gripper_values(values[:, 7], dataset)


def normalize_gripper_values(
    raw_values: np.ndarray,
    dataset: str,
) -> CanonicalGripperState:
    """Normalize an already extracted one-dimensional gripper trajectory."""
    raw = np.asarray(raw_values, dtype=np.float64).reshape(-1).copy()
    if not np.isfinite(raw).all():
        raise ValueError(f"{dataset} gripper state contains non-finite values")
    clipped = np.clip(raw, 0.0, 1.0)
    name = str(dataset).strip().lower()
    if name in {"fractal", "droid"}:
        # DROID's collector stores ``1 - measured_width / max_width``;
        # therefore 0 is fully open and 1 is closed.  This is the same
        # closedness convention used by Fractal, not Bridge's opening signal.
        closed = clipped
        opened = 1.0 - closed
        semantics = "closed_fraction"
    elif name == "bridge":
        opened = clipped
        closed = 1.0 - opened
        semantics = "open_fraction"
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return CanonicalGripperState(
        raw=raw,
        open_fraction=opened,
        closed_fraction=closed,
        semantics=semantics,
    )


def get_gripper_states(states: np.ndarray, dataset: str) -> np.ndarray:
    """
    提取gripper开合状态

    Args:
        states: state数组
        dataset: 数据集名称

    Returns:
        gripper_states: (T,) 原始数据集值。几何代码应调用
            :func:`normalize_gripper_states`，不要假设该值总是开度。
    """
    dataset = dataset.lower()

    if dataset in ['bridge', 'fractal', 'droid']:
        # 三者都存放在 state[7]；Bridge 是开度，Fractal/DROID 是闭合度。
        return states[:, 7].copy()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


# 测试代码
if __name__ == "__main__":
    print("Testing state extraction...")

    # 测试Bridge
    print("\n1. Testing Bridge (WidowX):")
    states_bridge = np.array([
        [0.29659736, 0.08721913, 0.09090666, 0.42201966, -0.1326292, 0.04135137, 0., 0.9913909],
        [0.2959166, 0.08480033, 0.07675162, 0.3958094, -0.10785922, 0.09630846, 0., 0.9913909]
    ])
    pos, quat = extract_bridge_eef_data(states_bridge)
    print(f"  Positions: {pos.shape}")
    print(f"    {pos[0]}")
    print(f"  Quaternions (wxyz): {quat.shape}")
    print(f"    {quat[0]}")

    # 测试Fractal
    print("\n2. Testing Fractal (Google Robot):")
    states_fractal = np.array([
        [0.1, 0.2, 0.3, 0.0, 0.0, 0.707, 0.707, 1.0],  # 示例：90度绕Z轴
        [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0, 1.0]      # 示例：单位四元数
    ])
    pos, quat = extract_fractal_eef_data(states_fractal)
    print(f"  Positions: {pos.shape}")
    print(f"    {pos[0]}")
    print(f"  Quaternions (wxyz): {quat.shape}")
    print(f"    {quat[0]}")

    print("\n✓ State extraction tests completed")
