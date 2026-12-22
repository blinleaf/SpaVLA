"""
Chunk-level language motion description utilities (v4).

Generates imperative-tone motion descriptions for three settings:
  Setting 1: single frame + instruction → predict motion (coarse metric bins)
  Setting 2: two frames → describe motion direction (stronger metric bins)
  Setting 3: two frames → motion distance (integer cm L2)

Robot base frame only. Sparse fixed order:
  forward/back → left/right → up/down → yaw → pitch → gripper

Usage:
    from annotator.utils.motion_description import (
        compute_delta, describe_setting1, describe_setting2, describe_setting3,
        DATASET_REGISTRY,
    )
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

# ── Bin definitions ──────────────────────────────────────────────────────────

CM_BINS = np.array([4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80], dtype=float)
DEG_BINS = np.array([10, 15, 20, 30, 45, 60, 90, 120, 150, 180], dtype=float)

# Thresholds
TRANS_THRESH_CM = 4.0   # per-axis minimum to report
ROT_THRESH_DEG = 8.0    # minimum rotation to report
DISP_BINS = np.arange(5, 105, 5, dtype=float)  # [5, 10, 15, ..., 100]

# ── Dataset registry ─────────────────────────────────────────────────────────

DATASET_REGISTRY = {
    "droid": {
        "root": "data/droid_1.0.0_lerobot",
        "fps": 15,
        "state_encoding": "pos_euler",   # [x,y,z,roll,pitch,yaw,pad,gripper]
        "camera_key": "observation.images.exterior_image_1_left",
    },
    "droid_v2": {
        "root": "data/droid_1.0.0_lerobot_7.5fps_v2",
        "fps": 7.5,
        "state_encoding": "pos_euler",
        "camera_key": "observation.images.exterior_image_1_left",
    },
    "fractal": {
        "root": "data/fractal20220817_data_0.1.0_lerobot",
        "fps": 3,
        "state_encoding": "pos_quat",    # [x,y,z,qx,qy,qz,qw,gripper]
        "camera_key": "observation.images.image",
    },
    "bridge": {
        "root": "data/bridge_orig_1.0.0_lerobot",
        "fps": 5,
        "state_encoding": "pos_euler",   # [x,y,z,roll,pitch,yaw,pad,gripper]
        "camera_key": "observation.images.image_0",
    },
    "fractal_v3": {
        "root": "data/fractal20220817_data_0.1.0_lerobot_v3",
        "fps": 3,
        "state_encoding": "pos_quat",
        "camera_key": "observation.images.image",
    },
    "bridge_v3": {
        "root": "data/bridge_orig_1.0.0_lerobot_v3",
        "fps": 5,
        "state_encoding": "pos_euler",
        "camera_key": "observation.images.image_0",
    },
}


# ── Quantization helpers ─────────────────────────────────────────────────────

def quantize_cm(val: float) -> int:
    """Snap absolute cm value to nearest CM_BIN. Returns int."""
    idx = int(np.argmin(np.abs(CM_BINS - val)))
    return int(CM_BINS[idx])


def quantize_deg(val: float) -> int:
    """Snap absolute degree value to nearest DEG_BIN. Returns int."""
    idx = int(np.argmin(np.abs(DEG_BINS - val)))
    return int(DEG_BINS[idx])


# ── Delta computation ────────────────────────────────────────────────────────

def compute_delta(s0: np.ndarray, s1: np.ndarray, encoding: str) -> dict:
    """
    Compute raw motion delta between two state vectors.

    Args:
        s0, s1: 8-dim state vectors
        encoding: 'pos_euler' or 'pos_quat'

    Returns:
        dict with keys: dx, dy, dz (cm), dpitch, dyaw (deg),
                        g0, g1 (gripper), disp (cm L2)
    """
    dx = (s1[0] - s0[0]) * 100.0
    dy = (s1[1] - s0[1]) * 100.0
    dz = (s1[2] - s0[2]) * 100.0

    if encoding == "pos_euler":
        rot0 = R.from_euler("xyz", s0[3:6])
        rot1 = R.from_euler("xyz", s1[3:6])
        g0, g1 = float(s0[7]), float(s1[7])
    elif encoding == "pos_quat":
        rot0 = R.from_quat(s0[3:7])   # scipy expects xyzw
        rot1 = R.from_quat(s1[3:7])
        g0, g1 = float(s0[7]), float(s1[7])
    else:
        raise ValueError(f"Unknown encoding: {encoding}")

    delta_rot = rot1 * rot0.inv()
    euler = delta_rot.as_euler("xyz", degrees=True)
    droll = float(euler[0])
    dpitch = float(euler[1])
    dyaw = float(euler[2])

    disp = float(np.sqrt(dx**2 + dy**2 + dz**2))

    return dict(dx=dx, dy=dy, dz=dz, droll=droll, dpitch=dpitch, dyaw=dyaw,
                g0=g0, g1=g1, disp=disp)


# ── Gripper description ──────────────────────────────────────────────────────

def _gripper_text(g0: float, g1: float) -> str:
    """Imperative gripper clause."""
    if g0 >= 0.5 and g1 < 0.5:
        return "close the gripper"
    if g0 < 0.5 and g1 >= 0.5:
        return "open the gripper"
    if g1 >= 0.5:
        return "keep the gripper open"
    return "keep the gripper closed"


# ── Motion parts (sparse fixed order) ────────────────────────────────────────

def _motion_parts_binned(delta: dict, top_trans: int = 2, top_rot: int = 2):
    """
    Build ordered motion phrases using quantized bins.
    Fixed order: forward/back → left/right → up/down → roll → yaw → pitch.
    Translation: keep top-`top_trans` axes >= TRANS_THRESH_CM.
    Rotation: keep top-`top_rot` axes >= ROT_THRESH_DEG.
    """
    dx, dy, dz = delta["dx"], delta["dy"], delta["dz"]
    droll, dpitch, dyaw = delta["droll"], delta["dpitch"], delta["dyaw"]

    # Translation candidates in fixed order
    trans_cands = []
    for val, pos_word, neg_word in [
        (dx, "forward", "backward"),
        (dy, "left", "right"),
        (dz, "up", "down"),
    ]:
        if abs(val) >= TRANS_THRESH_CM:
            q = quantize_cm(abs(val))
            word = pos_word if val > 0 else neg_word
            trans_cands.append((abs(val), f"about {q} cm {word}"))

    # Keep top-N by magnitude, but preserve fixed order
    if len(trans_cands) > top_trans:
        mag_sorted = sorted(trans_cands, key=lambda x: x[0], reverse=True)
        keep = {desc for _, desc in mag_sorted[:top_trans]}
        trans_cands = [(m, d) for m, d in trans_cands if d in keep]

    # Rotation candidates in fixed order: roll → yaw → pitch
    rot_cands = []
    for val, pos_word, neg_word in [
        (droll, "roll left", "roll right"),
        (dyaw, "yaw left", "yaw right"),
        (dpitch, "pitch up", "pitch down"),
    ]:
        if abs(val) >= ROT_THRESH_DEG:
            q = quantize_deg(abs(val))
            word = pos_word if val > 0 else neg_word
            rot_cands.append((abs(val), f"{word} about {q} degrees"))

    if len(rot_cands) > top_rot:
        mag_sorted = sorted(rot_cands, key=lambda x: x[0], reverse=True)
        keep = {desc for _, desc in mag_sorted[:top_rot]}
        rot_cands = [(m, d) for m, d in rot_cands if d in keep]

    trans_parts = [d for _, d in trans_cands]
    rot_parts = [d for _, d in rot_cands]
    return trans_parts, rot_parts


# ── Setting descriptions ─────────────────────────────────────────────────────

def _format_motion(trans_parts, rot_parts, grip):
    """Format motion description: translation; rotation; gripper."""
    segments = []
    if trans_parts:
        segments.append("Move " + " and ".join(trans_parts))
    if rot_parts:
        segments.append(" and ".join(rot_parts))
    if not segments:
        segments.append("Stay in place")
    segments.append(grip)
    return "; ".join(segments) + "."


def describe_setting1(delta: dict) -> str:
    """
    Setting 1: coarse metric imperative (single frame + instruction → predict).
    Uses quantized bins. Only for episodes WITH language instruction.
    """
    trans_parts, rot_parts = _motion_parts_binned(delta)
    grip = _gripper_text(delta["g0"], delta["g1"])
    return _format_motion(trans_parts, rot_parts, grip)


def describe_setting2(delta: dict) -> str:
    """
    Setting 2: stronger metric imperative (two frames → describe direction).
    Uses quantized bins. For ALL episodes.
    """
    trans_parts, rot_parts = _motion_parts_binned(delta)
    grip = _gripper_text(delta["g0"], delta["g1"])
    return _format_motion(trans_parts, rot_parts, grip)


def describe_setting3(delta: dict) -> str:
    """
    Setting 3: L2 displacement quantized to 5cm bins (two frames → distance).
    For ALL episodes.
    """
    disp = delta["disp"]
    if disp < TRANS_THRESH_CM:
        return "Stay in place."
    idx = int(np.argmin(np.abs(DISP_BINS - disp)))
    cm = int(DISP_BINS[idx])
    return f"The gripper moved about {cm} cm."
