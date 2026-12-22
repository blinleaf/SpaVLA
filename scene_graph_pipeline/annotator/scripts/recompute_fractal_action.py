#!/usr/bin/env python3
"""
Recompute fractal action as delta state (state[t+1] - state[t]).
Only modifies action column in parquet. Videos and other columns unchanged.
Last frame action kept as-is.

Copies entire dataset to dst with v2 suffix, only parquet action column changed.

Shard mode: --start_ep / --end_ep
Merge mode: --merge_meta (recompute stats, copy other meta)

Usage:
    # Shard (DLC)
    python annotator/scripts/recompute_fractal_action.py \
        --src data/fractal20220817_data_0.1.0_lerobot \
        --dst data/fractal20220817_data_0.1.0_lerobot_v2 \
        --start_ep 0 --end_ep 1000 --workers 8

    # Merge (after all shards)
    python annotator/scripts/recompute_fractal_action.py \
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


def _process_episode(args):
    """Recompute action for one episode."""
    src_pf, dst_pf, ep_idx = args
    try:
        df = pd.read_parquet(src_pf)
        states = np.stack(df["observation.state"].values)
        actions = np.stack(df["action"].values)
        T = len(df)

        # action[t] = state[t+1,:7] - state[t,:7] for t < T-1
        # action dim is 7, state dim is 8 (last is gripper)
        # action = [dx,dy,dz, drx,dry,drz, gripper]
        new_actions = actions.copy()
        if T > 1:
            # Position + rotation: state[t+1,:6] - state[t,:6]
            new_actions[:-1, :6] = states[1:, :6] - states[:-1, :6]
            # Gripper: absolute value from next state
            new_actions[:-1, 6] = states[1:, 7]
        # Last frame: keep original action unchanged

        df["action"] = [new_actions[i] for i in range(T)]

        Path(dst_pf).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dst_pf, index=False)

        return ep_idx, None
    except Exception as e:
        return ep_idx, str(e)


def run_shard(args):
    src, dst = Path(args.src), Path(args.dst)

    selected = []
    for ep_idx in range(args.start_ep, args.end_ep):
        chunk = ep_idx // 1000
        sp = src / "data" / f"chunk-{chunk:03d}" / f"episode_{ep_idx:06d}.parquet"
        if sp.exists():
            dp = dst / "data" / f"chunk-{chunk:03d}" / f"episode_{ep_idx:06d}.parquet"
            selected.append((str(sp), str(dp), ep_idx))

    print(f"[shard] episodes [{args.start_ep}, {args.end_ep}): "
          f"{len(selected)} files, workers={args.workers}")

    # Also symlink videos (no change needed)
    for ep_idx in range(args.start_ep, args.end_ep):
        chunk = ep_idx // 1000
        src_vid_dir = src / "videos" / f"chunk-{chunk:03d}"
        dst_vid_dir = dst / "videos" / f"chunk-{chunk:03d}"
        if src_vid_dir.exists() and not dst_vid_dir.exists():
            dst_vid_dir.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(str(src_vid_dir), str(dst_vid_dir))
            except FileExistsError:
                pass

    ok, errors = 0, 0
    with Pool(args.workers) as pool:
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

    # Copy meta files
    print("[merge 1/3] Copying meta ...")
    (dst / "meta").mkdir(parents=True, exist_ok=True)
    for f in ["tasks.jsonl", "episodes.jsonl"]:
        shutil.copy2(src / "meta" / f, dst / "meta" / f)

    # Recompute stats from sampled parquets
    print("[merge 2/3] Computing stats.json ...")
    import glob as globmod
    parquets = sorted(globmod.glob(
        os.path.join(str(dst), "data", "chunk-*", "episode_*.parquet")))

    rng = np.random.RandomState(42)
    n_sample = max(1, int(len(parquets) * 0.02))
    sampled = rng.choice(parquets, size=n_sample, replace=False)

    all_states, all_actions = [], []
    for pf in sampled:
        df = pd.read_parquet(pf)
        all_states.append(np.stack(df["observation.state"].values))
        all_actions.append(np.stack(df["action"].values))

    states = np.concatenate(all_states)
    actions = np.concatenate(all_actions)

    # Load original stats, only update action stats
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

    # Copy info.json, update action names
    print("[merge 3/3] Writing info.json ...")
    with open(src / "meta" / "info.json") as f:
        info = json.load(f)

    if "action" in info.get("features", {}):
        info["features"]["action"]["names"] = {
            "motors": ["dx", "dy", "dz", "drx", "dry", "drz", "gripper"]
        }

    with open(dst / "meta" / "info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"Done! {len(parquets)} episodes processed")


def main():
    parser = argparse.ArgumentParser(
        description="Recompute fractal/bridge action as delta state")
    parser.add_argument("--src", type=str, required=True)
    parser.add_argument("--dst", type=str, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--start_ep", type=int, default=None)
    parser.add_argument("--end_ep", type=int, default=None)
    parser.add_argument("--merge_meta", action="store_true")
    args = parser.parse_args()

    if args.merge_meta:
        run_merge(args)
    elif args.start_ep is not None and args.end_ep is not None:
        run_shard(args)
    else:
        parser.error("Specify --start_ep/--end_ep or --merge_meta")


if __name__ == "__main__":
    main()
