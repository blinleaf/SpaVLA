#!/usr/bin/env python
"""Validate one exported ManiSpatial-565K LeRobot root with the official LeRobotDataset loader.

Works with lerobot 0.3.3 (v2.1 roots) and lerobot >= 0.4 (v3.0 roots). Checks:
  * loader opens the root; frame / episode / task counts match meta and the build receipts;
  * annotations: every QA points at an existing episode, an in-range frame and a stored camera;
  * sampled QA frames (and first/last frames of sampled episodes) decoded by the loader are
    pixel-identical to the same frame decoded directly from the UPSTREAM source video;
  * state / action / timestamp of those rows equal the upstream parquet rows;
  * the loader's task string equals the episode's instruction (case-insensitive).

  python validate_lerobot.py --root <root> --source-root <upstream lerobot root> \
      --receipts <build>/<repo>/v21_episode_receipts.jsonl --report <json>
"""
import argparse
import json
import random
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def decode_frame(path, index):
    with av.open(str(path)) as cont:
        for n, frame in enumerate(cont.decode(video=0)):
            if n == index:
                return frame.to_ndarray(format="rgb24")
    raise IndexError(f"{path}: no frame {index}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--receipts", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--qa-samples", type=int, default=300)
    ap.add_argument("--episode-samples", type=int, default=100)
    ap.add_argument("--video-backend", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import lerobot
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root, src_root = Path(args.root), Path(args.source_root)
    info = json.load(open(root / "meta/info.json"))
    kw = {"root": root}
    if args.video_backend:
        kw["video_backend"] = args.video_backend
    ds = LeRobotDataset(repo_id=f"local/{root.name}", **kw)
    version = info["codebase_version"]
    rep = {"root": str(root), "codebase_version": version, "lerobot": getattr(lerobot, "__version__", "?"),
           "video_backend": getattr(ds, "video_backend", getattr(ds, "_video_backend", None))}

    receipts = load_jsonl(args.receipts)
    n_eps = len(receipts)
    assert ds.num_episodes == n_eps == info["total_episodes"], (ds.num_episodes, n_eps, info["total_episodes"])
    assert len(ds) == ds.num_frames == info["total_frames"] == sum(r["length"] for r in receipts)
    rep.update(episodes=n_eps, frames=len(ds), tasks=info["total_tasks"])

    if version == "v2.1":
        ep_from = ds.episode_data_index["from"].numpy()
        ep_len = (ds.episode_data_index["to"] - ds.episode_data_index["from"]).numpy()
    else:
        eps = ds.meta.episodes
        ep_from = np.asarray(eps["dataset_from_index"])
        ep_len = np.asarray(eps["dataset_to_index"]) - ep_from
        assert list(eps["episode_index"]) == list(range(n_eps))
        # every episode's slice of the concatenated video must last exactly length / fps
        worst = 0.0
        for key in ds.meta.video_keys:
            dur = np.asarray(eps[f"videos/{key}/to_timestamp"]) - np.asarray(eps[f"videos/{key}/from_timestamp"])
            worst = max(worst, float(np.abs(dur - ep_len / info["fps"]).max()))
        assert worst < 1e-3, worst
        rep["max_episode_video_duration_error_s"] = worst
        if "source_episode_index" in eps.column_names:
            rep["episodes_meta_has_source_episode_index"] = True
    assert ep_len.tolist() == [r["length"] for r in receipts]

    ann_eps = load_jsonl(root / "annotations/episodes.jsonl")
    qas = load_jsonl(root / "annotations/spatial_qa.jsonl")
    assert [e["episode_index"] for e in ann_eps] == list(range(n_eps))
    assert [e["length"] for e in ann_eps] == ep_len.tolist()
    video_keys = list(ds.meta.video_keys)
    uids = set()
    for q in qas:
        e = ann_eps[q["episode_index"]]
        assert q["source_episode_index"] == e["source_episode_index"], q["uid"]
        assert q["camera"] in video_keys, q["uid"]
        assert all(0 <= i < e["length"] for i in q["frame_indices"]), q["uid"]
        assert q["uid"] not in uids
        uids.add(q["uid"])
    rep["qa"] = len(qas)

    rng = random.Random(args.seed)
    checks = [(q["episode_index"], f, q["camera"]) for q in rng.sample(qas, min(args.qa_samples, len(qas)))
              for f in q["frame_indices"]]
    for ep in rng.sample(range(n_eps), min(args.episode_samples, n_eps)):
        for f in (0, int(ep_len[ep]) - 1):
            checks.extend((ep, f, k) for k in video_keys)
    pq_cache = {}
    n_px = 0
    for ep, f, key in checks:
        src_ep = receipts[ep]["src_ep"]
        item = ds[int(ep_from[ep]) + f]
        assert int(item["episode_index"]) == ep and int(item["frame_index"]) == f, (ep, f)
        got = (item[key].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
        ref = decode_frame(src_root / f"videos/chunk-{src_ep // 1000:03d}/{key}/episode_{src_ep:06d}.mp4", f)
        assert got.shape == ref.shape and np.array_equal(got, ref), (ep, f, key, np.abs(got.astype(int) - ref).max())
        n_px += 1
        if src_ep not in pq_cache:
            pq_cache[src_ep] = pq.read_table(
                src_root / f"data/chunk-{src_ep // 1000:03d}/episode_{src_ep:06d}.parquet").to_pydict()
        src = pq_cache[src_ep]
        for col in ("observation.state", "action"):
            assert np.array_equal(item[col].numpy(), np.asarray(src[col][f], dtype=np.float32)), (ep, f, col)
        assert abs(float(item["timestamp"]) - src["timestamp"][f]) < 1e-6, (ep, f)
        assert item["task"].strip().lower() == ann_eps[ep]["instruction"].strip().lower(), (ep, item["task"])
        assert int(item["source_episode_index"]) == ann_eps[ep]["source_episode_index"], ep
    rep["pixel_identical_frames_checked"] = n_px
    rep["ok"] = True
    json.dump(rep, open(args.report, "w"), indent=2)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
