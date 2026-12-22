#!/usr/bin/env python3
"""
Recompute action as unified delta EEF for bridge / fractal datasets.

Action format: [dx, dy, dz, droll, dpitch, dyaw, gripper_next_abs]
  - Translation: state[t+1, :3] - state[t, :3]
  - Rotation: (R1 * R0.inv()).as_rotvec()
  - Gripper: state[t+1, 7] (absolute)
  - Last frame: keep original action unchanged

Rotation parsing depends on --rot_repr:
  - euler: state[3:6] is euler xyz (bridge)
  - quat:  state[3:7] is quaternion [x,y,z,w] (fractal)

Copies entire dataset to v2, then modifies action column in parquet in-place.

Shard mode: cp chunk dirs (data + videos) then recompute action in parquet
Merge mode: cp meta, recompute stats/info

Usage:
    # Bridge shard
    python annotator/scripts/recompute_action_delta_eef.py \
        --src .../bridge_orig_1.0.0_lerobot \
        --dst .../bridge_orig_1.0.0_lerobot_v2 \
        --rot_repr euler --start_ep 0 --end_ep 1000

    # Fractal shard
    python annotator/scripts/recompute_action_delta_eef.py \
        --src .../fractal20220817_data_0.1.0_lerobot \
        --dst .../fractal20220817_data_0.1.0_lerobot_v2 \
        --rot_repr quat --start_ep 0 --end_ep 1000

    # Merge (after all shards)
    python annotator/scripts/recompute_action_delta_eef.py \
        --src ... --dst ... --merge_meta
"""

import argparse
import json
import os
import shutil
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R


def compute_delta_eef(states: np.ndarray, rot_repr: str) -> np.ndarray:
    """Compute delta EEF actions from consecutive states.

    Returns (T-1, 7): [dx,dy,dz, droll,dpitch,dyaw, gripper_next_abs]
    """
    T = len(states)
    actions = np.zeros((T - 1, 7), dtype=np.float32)

    # Translation delta
    actions[:, :3] = states[1:, :3] - states[:-1, :3]

    # Rotation delta via rotvec
    if rot_repr == "euler":
        r0 = R.from_euler('xyz', states[:-1, 3:6])
        r1 = R.from_euler('xyz', states[1:, 3:6])
    elif rot_repr == "quat":
        r0 = R.from_quat(states[:-1, 3:7])  # [x,y,z,w]
        r1 = R.from_quat(states[1:, 3:7])
    else:
        raise ValueError(f"Unknown rot_repr: {rot_repr}")

    actions[:, 3:6] = (r1 * r0.inv()).as_rotvec().astype(np.float32)

    # Gripper: absolute value from next state
    actions[:, 6] = states[1:, 7]

    return actions


# Global variable set by worker initializer
_rot_repr = None

def _init_worker(rot_repr):
    global _rot_repr
    _rot_repr = rot_repr


def _process_episode(args):
    """Recompute action for one episode, write new parquet to dst."""
    src_pf, dst_pf, ep_idx = args
    try:
        df = pd.read_parquet(src_pf)
        states = np.stack(df["observation.state"].values)
        actions = np.stack(df["action"].values)
        T = len(df)

        if T > 1:
            new_actions = np.zeros((T, 7), dtype=np.float32)
            delta = compute_delta_eef(states, _rot_repr)  # (T-1, 7)
            new_actions[:-1] = delta
            new_actions[-1] = actions[-1]  # keep last frame original
            df["action"] = [new_actions[i] for i in range(T)]

        Path(dst_pf).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dst_pf, index=False)

        return ep_idx, None
    except Exception as e:
        return ep_idx, str(e)


def run_shard(args):
    src, dst = Path(args.src), Path(args.dst)

    # Symlink video chunk dirs
    seen_chunks = set()
    for ep_idx in range(args.start_ep, args.end_ep):
        chunk = ep_idx // 1000
        if chunk in seen_chunks:
            continue
        seen_chunks.add(chunk)
        src_vid = src / "videos" / f"chunk-{chunk:03d}"
        dst_vid = dst / "videos" / f"chunk-{chunk:03d}"
        if src_vid.exists() and not dst_vid.exists():
            dst_vid.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(str(src_vid), str(dst_vid))
            except FileExistsError:
                pass

    # Recompute action: read src parquet, write new parquet to dst
    selected = []
    for ep_idx in range(args.start_ep, args.end_ep):
        chunk = ep_idx // 1000
        sp = src / "data" / f"chunk-{chunk:03d}" / f"episode_{ep_idx:06d}.parquet"
        dp = dst / "data" / f"chunk-{chunk:03d}" / f"episode_{ep_idx:06d}.parquet"
        if sp.exists():
            selected.append((str(sp), str(dp), ep_idx))

    print(f"[shard] episodes [{args.start_ep}, {args.end_ep}): "
          f"{len(selected)} files, rot={args.rot_repr}, workers={args.workers}")

    ok, errors = 0, 0
    with Pool(args.workers, initializer=_init_worker,
              initargs=(args.rot_repr,)) as pool:
        for i, (ep_idx, err) in enumerate(
                pool.imap_unordered(_process_episode, selected, chunksize=16)):
            if err:
                errors += 1
                print(f"  ERROR ep {ep_idx}: {err}")
            else:
                ok += 1
            if (i + 1) % 500 == 0:
                print(f"  ... {i+1}/{len(selected)} done")

    print(f"[shard] Done: {ok} ok, {errors} errors")


def run_merge(args):
    src, dst = Path(args.src), Path(args.dst)

    print("[merge 1/3] Copying meta ...")
    (dst / "meta").mkdir(parents=True, exist_ok=True)
    # Copy all meta files first
    for f in (src / "meta").iterdir():
        dst_f = dst / "meta" / f.name
        if f.is_file() and not dst_f.exists():
            shutil.copy2(str(f), str(dst_f))

    print("[merge 2/3] Computing stats.json ...")
    import glob as globmod
    parquets = sorted(globmod.glob(
        os.path.join(str(dst), "data", "chunk-*", "episode_*.parquet")))

    rng = np.random.RandomState(42)
    n_sample = max(1, int(len(parquets) * 0.02))
    sampled = rng.choice(parquets, size=n_sample, replace=False)

    all_actions = []
    for pf in sampled:
        df = pd.read_parquet(pf)
        all_actions.append(np.stack(df["action"].values))
    actions = np.concatenate(all_actions)

    with open(src / "meta" / "stats.json") as f:
        stats = json.load(f)

    stats["action"] = {
        "mean": actions.mean(axis=0).tolist(),
        "std": actions.std(axis=0).tolist(),
        "max": actions.max(axis=0).tolist(),
        "min": actions.min(axis=0).tolist(),
    }

    with open(dst / "meta" / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("[merge 3/3] Writing info.json ...")
    with open(src / "meta" / "info.json") as f:
        info = json.load(f)

    if "action" in info.get("features", {}):
        info["features"]["action"]["names"] = {
            "motors": ["dx", "dy", "dz", "droll", "dpitch", "dyaw",
                        "gripper"]
        }

    with open(dst / "meta" / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"Done! {len(parquets)} episodes")


def main():
    parser = argparse.ArgumentParser(
        description="Recompute action as unified delta EEF")
    parser.add_argument("--src", type=str, required=True)
    parser.add_argument("--dst", type=str, required=True)
    parser.add_argument("--rot_repr", type=str, choices=["euler", "quat"],
                        help="euler (bridge) or quat (fractal)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--start_ep", type=int, default=None)
    parser.add_argument("--end_ep", type=int, default=None)
    parser.add_argument("--merge_meta", action="store_true")
    args = parser.parse_args()

    if args.merge_meta:
        run_merge(args)
    elif args.start_ep is not None and args.end_ep is not None:
        if not args.rot_repr:
            parser.error("--rot_repr required for shard mode")
        run_shard(args)
    else:
        parser.error("Specify --start_ep/--end_ep or --merge_meta")


if __name__ == "__main__":
    main()
