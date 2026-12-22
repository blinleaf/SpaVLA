#!/usr/bin/env python3
"""
Downsample DROID dataset from 15fps to 7.5fps (factor=2) and recompute
actions as delta EEF (state[t+1] - state[t]) instead of normalized velocity.

Two modes:
  1) shard mode (DLC workers): process a range of episodes (parquet + video)
     python downsample_droid.py --src ... --dst ... --start_ep 0 --end_ep 1000 --workers 8

  2) merge mode (run once after all shards finish): fix global index, write meta
     python downsample_droid.py --src ... --dst ... --merge_meta
"""

import argparse
import json
import os
import shutil
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

CAMERAS = [
    "observation.images.exterior_image_1_left",
    "observation.images.exterior_image_2_left",
    "observation.images.wrist_image_left",
]


# ── Delta EEF computation ───────────────────────────────────────────────────

def compute_delta_eef(states: np.ndarray) -> np.ndarray:
    """Compute delta EEF actions from consecutive states.

    Args:
        states: (T, 8) — [x, y, z, roll, pitch, yaw, pad, gripper]

    Returns:
        actions: (T-1, 7) — [dx, dy, dz, droll, dpitch, dyaw, gripper_abs]
        Last frame is dropped (no next state to compute delta).
    """
    T = len(states)
    actions = np.zeros((T - 1, 7), dtype=np.float32)

    # Translation delta
    actions[:, :3] = states[1:, :3] - states[:-1, :3]

    # Rotation delta via rotvec (handles ±π wrapping correctly)
    r0 = R.from_euler('xyz', states[:-1, 3:6])
    r1 = R.from_euler('xyz', states[1:, 3:6])
    actions[:, 3:6] = (r1 * r0.inv()).as_rotvec().astype(np.float32)

    # Gripper: absolute target (next frame's gripper state)
    actions[:, 6] = states[1:, 7]

    return actions


# ── Per-episode worker ───────────────────────────────────────────────────────

def _process_episode(args):
    """Downsample one episode: parquet + videos."""
    src_parquet, dst_parquet, src_root, dst_root, factor, episode_index = args
    try:
        # Skip if parquet already exists (resume support)
        if Path(dst_parquet).exists():
            df_ds = pd.read_parquet(dst_parquet)
            new_len = len(df_ds)
        else:
            df = pd.read_parquet(src_parquet)
            df_ds = df.iloc[::factor].reset_index(drop=True)

            states = np.stack(df_ds["observation.state"].values)
            new_actions = compute_delta_eef(states)  # (T-1, 7)

            # Drop last frame (no next state to compute delta)
            df_ds = df_ds.iloc[:-1].reset_index(drop=True)
            new_len = len(df_ds)

            df_ds["action"] = [new_actions[i] for i in range(new_len)]
            df_ds["frame_index"] = np.arange(new_len, dtype=np.int64)
            df_ds["index"] = np.zeros(new_len, dtype=np.int64)

            Path(dst_parquet).parent.mkdir(parents=True, exist_ok=True)
            df_ds.to_parquet(dst_parquet, index=False)

        # Downsample videos
        chunk_str = Path(src_parquet).parent.name
        ep_stem = Path(src_parquet).stem
        for cam in CAMERAS:
            src_vid = Path(src_root) / "videos" / chunk_str / cam / f"{ep_stem}.mp4"
            dst_vid = Path(dst_root) / "videos" / chunk_str / cam / f"{ep_stem}.mp4"
            if src_vid.exists():
                dst_vid.parent.mkdir(parents=True, exist_ok=True)
                if dst_vid.exists():
                    continue
                cmd = [
                    "ffmpeg", "-y", "-i", str(src_vid),
                    "-vf", f"select=not(mod(n\\,{factor}))",
                    "-vsync", "vfr",
                    "-c:v", "libx264", "-crf", "23", "-preset", "fast",
                    "-r", str(15.0 / factor),
                    str(dst_vid),
                ]
                subprocess.run(cmd, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, check=True)

        return episode_index, new_len, None
    except Exception as e:
        return episode_index, 0, str(e)


# ── Stats computation ────────────────────────────────────────────────────────

def compute_stats_from_parquets(dst_root: str, src_root: str,
                                sample_ratio: float = 0.01):
    """Compute dataset stats by sampling parquet files."""
    import glob as globmod
    parquets = sorted(globmod.glob(
        os.path.join(dst_root, "data", "chunk-*", "episode_*.parquet")))

    rng = np.random.RandomState(42)
    n_sample = max(1, int(len(parquets) * sample_ratio))
    sampled = rng.choice(parquets, size=n_sample, replace=False)

    all_states, all_actions, all_timestamps = [], [], []
    all_frame_idx, all_ep_idx, all_index, all_task_idx = [], [], [], []

    for pf in sampled:
        df = pd.read_parquet(pf)
        all_states.append(np.stack(df["observation.state"].values))
        all_actions.append(np.stack(df["action"].values))
        all_timestamps.append(df["timestamp"].values)
        all_frame_idx.append(df["frame_index"].values)
        all_ep_idx.append(df["episode_index"].values)
        all_index.append(df["index"].values)
        all_task_idx.append(df["task_index"].values)

    def _stats(arr):
        return {
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
            "max": arr.max(axis=0).tolist(),
            "min": arr.min(axis=0).tolist(),
        }

    def _stats_1d(arr):
        return {
            "mean": [float(arr.mean())],
            "std": [float(arr.std())],
            "max": [float(arr.max())],
            "min": [float(arr.min())],
        }

    states = np.concatenate(all_states)
    actions = np.concatenate(all_actions)
    timestamps = np.concatenate(all_timestamps)
    frame_idxs = np.concatenate(all_frame_idx)
    ep_idxs = np.concatenate(all_ep_idx)
    indexes = np.concatenate(all_index)
    task_idxs = np.concatenate(all_task_idx)

    # Image stats: copy from source (pixel distribution unchanged)
    stats = {}
    src_stats_path = Path(src_root) / "meta" / "stats.json"
    if src_stats_path.exists():
        with open(src_stats_path) as f:
            src_stats = json.load(f)
        for cam in CAMERAS:
            if cam in src_stats:
                stats[cam] = src_stats[cam]

    stats["observation.state"] = _stats(states)
    stats["action"] = _stats(actions)
    stats["timestamp"] = _stats_1d(timestamps)
    stats["frame_index"] = _stats_1d(frame_idxs)
    stats["episode_index"] = _stats_1d(ep_idxs)
    stats["index"] = _stats_1d(indexes)
    stats["task_index"] = _stats_1d(task_idxs)

    return stats


# ── Shard mode: process a range of episodes ──────────────────────────────────

def run_shard(args):
    src, dst = Path(args.src), Path(args.dst)
    factor = args.factor

    # Directly construct paths for the episode range (no glob needed)
    selected = []
    for ep_idx in range(args.start_ep, args.end_ep):
        chunk = ep_idx // 1000
        sp = src / "data" / f"chunk-{chunk:03d}" / f"episode_{ep_idx:06d}.parquet"
        if sp.exists():
            selected.append((str(sp), ep_idx))

    print(f"[shard] episodes [{args.start_ep}, {args.end_ep}): "
          f"{len(selected)} files, workers={args.workers}")

    worker_args = []
    for sp, ep_idx in selected:
        rel = os.path.relpath(sp, str(src))
        dp = os.path.join(str(dst), rel)
        worker_args.append((sp, dp, str(src), str(dst), factor, ep_idx))

    ok, errors = 0, 0
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for i, (ep_idx, new_len, err) in enumerate(
                    pool.imap_unordered(_process_episode, worker_args,
                                        chunksize=4)):
                if err:
                    errors += 1
                    print(f"  ERROR ep {ep_idx}: {err}")
                else:
                    ok += 1
                if (i + 1) % 200 == 0:
                    print(f"  ... {i+1}/{len(worker_args)} done")
    else:
        for i, wa in enumerate(worker_args):
            ep_idx, new_len, err = _process_episode(wa)
            if err:
                errors += 1
                print(f"  ERROR ep {ep_idx}: {err}")
            else:
                ok += 1
            if (i + 1) % 100 == 0:
                print(f"  ... {i+1}/{len(worker_args)} done")

    print(f"[shard] Done: {ok} ok, {errors} errors")


# ── Merge mode: fix global index + write all meta ───────────────────────────

def run_merge(args):
    src, dst = Path(args.src), Path(args.dst)
    factor = args.factor

    # Copy tasks.jsonl
    print("[merge 1/4] Copying meta/tasks.jsonl ...")
    (dst / "meta").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "meta" / "tasks.jsonl", dst / "meta" / "tasks.jsonl")

    # Fix global index + write episodes.jsonl
    print("[merge 2/4] Fixing global index & writing episodes.jsonl ...")
    src_episodes = []
    with open(src / "meta" / "episodes.jsonl") as f:
        for line in f:
            src_episodes.append(json.loads(line))

    global_index = 0
    episodes_out = []
    missing = 0
    for ep_info in src_episodes:
        ep_idx = ep_info["episode_index"]
        chunk = ep_idx // 1000
        pf = dst / "data" / f"chunk-{chunk:03d}" / f"episode_{ep_idx:06d}.parquet"
        if not pf.exists():
            missing += 1
            continue

        df = pd.read_parquet(pf)
        new_len = len(df)
        if new_len == 0:
            # Remove empty parquet (original had <=2 frames)
            pf.unlink()
            missing += 1
            continue
        df["index"] = np.arange(global_index, global_index + new_len,
                                dtype=np.int64)
        df.to_parquet(pf, index=False)

        episodes_out.append({
            "episode_index": ep_idx,
            "tasks": ep_info["tasks"],
            "length": new_len,
        })
        global_index += new_len

    with open(dst / "meta" / "episodes.jsonl", "w") as f:
        for ep in episodes_out:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    total_frames = global_index
    print(f"       {len(episodes_out)} episodes, {total_frames} frames, "
          f"{missing} missing")

    # Compute stats.json
    print("[merge 3/4] Computing stats.json ...")
    stats = compute_stats_from_parquets(str(dst), str(src),
                                        args.stats_sample_ratio)
    with open(dst / "meta" / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # Write info.json
    print("[merge 4/4] Writing info.json ...")
    with open(src / "meta" / "info.json") as f:
        info = json.load(f)

    new_fps = info["fps"] / factor
    info["fps"] = new_fps
    info["total_frames"] = total_frames
    info["total_episodes"] = len(episodes_out)
    for cam in CAMERAS:
        if cam in info.get("features", {}):
            feat_info = info["features"][cam].get("info", {})
            feat_info["video.fps"] = new_fps
            feat_info["video.codec"] = "h264"
    if "action" in info.get("features", {}):
        info["features"]["action"]["names"] = {
            "motors": ["dx", "dy", "dz", "droll", "dpitch", "dyaw",
                        "gripper"]
        }

    with open(dst / "meta" / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"\nDone! Output: {dst}")
    print(f"  Episodes: {len(episodes_out)}")
    print(f"  Frames:   {total_frames}")
    print(f"  FPS:      {new_fps}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Downsample DROID dataset and recompute delta EEF actions")
    parser.add_argument("--src", type=str, required=True)
    parser.add_argument("--dst", type=str, required=True)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stats_sample_ratio", type=float, default=0.01)

    # Shard mode
    parser.add_argument("--start_ep", type=int, default=None,
                        help="Start episode index (inclusive)")
    parser.add_argument("--end_ep", type=int, default=None,
                        help="End episode index (exclusive)")

    # Merge mode
    parser.add_argument("--merge_meta", action="store_true",
                        help="Merge mode: fix global index + write meta")

    args = parser.parse_args()

    if args.merge_meta:
        run_merge(args)
    elif args.start_ep is not None and args.end_ep is not None:
        run_shard(args)
    else:
        parser.error("Specify --start_ep/--end_ep for shard mode, "
                     "or --merge_meta for merge mode")


if __name__ == "__main__":
    main()
