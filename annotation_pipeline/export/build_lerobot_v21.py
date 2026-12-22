#!/usr/bin/env python
"""Export ManiSpatial-565K as three LeRobot v2.1 datasets (bridge, fractal, droid).

Each dataset keeps only the episodes that carry QA and only the camera streams the QA refer to.
Episodes are re-indexed contiguously (sorted by upstream episode index); the upstream index is
kept as `source_episode_index` in the parquet rows, meta/episodes.jsonl and the annotations.
Parquet rows are rewritten only in episode_index / index / task_index (+ the new
source_episode_index column); state, action, timestamps and frame indices are copied unchanged.
Videos are byte-identical copies of the upstream files (no re-encode), so QA frame indices stay exact.

Must run with lerobot==0.3.3 (codebase v2.1):
  <venv_lr033>/bin/python build_lerobot_v21.py --sources configs/sources.json --out <release_root>/v2.1 --build-dir <release_root>/build
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

DATASETS = {
    "bridge": {
        "repo_name": "ManiSpatial-565K-bridge",
        "video_keys": ["observation.images.image_0"],
        "carry_columns": [],
    },
    "fractal": {
        "repo_name": "ManiSpatial-565K-fractal",
        "video_keys": ["observation.images.image"],
        "carry_columns": [],
    },
    "droid": {
        "repo_name": "ManiSpatial-565K-droid",
        "video_keys": ["observation.images.exterior_image_1_left", "observation.images.exterior_image_2_left"],
        # already present in the 5 Hz DROID parquet: upstream (15 Hz) episode / frame index
        "carry_columns": ["source_episode_index", "source_frame_index"],
    },
}
QA_COPY = ("id", "family", "task_family", "category", "subtype", "format")
SPATIAL_METRIC_KEYS = {"kind", "value", "unit", "interval", "verified", "quality", "source"}
SOL_METRIC_KEYS = {"kind", "value_m", "value_cm", "interval_m", "interval_cm", "uncertainty_rule",
                   "metric_verified", "quality", "wording"}
SCALE_KEYS = {"method", "focal", "focal_px", "factor", "original_value", "original_interval"}


def sha256_file(path, bufsize=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(rows, path):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- QA conversion
def release_metric(m):
    if m is None:
        return None
    keys = set(m)
    if keys - {"scale_correction"} == SPATIAL_METRIC_KEYS:
        assert m["unit"] == "cm" and m["source"] == "upstream_scene_graph", m
        # scale_correction is always present (null if not rescaled) so the column has one Arrow schema
        out = {"kind": m["kind"], "value": m["value"], "unit": "cm", "interval": m["interval"],
               "verified": m["verified"], "quality": m["quality"], "scale_correction": None}
        if "scale_correction" in m:
            assert set(m["scale_correction"]) == SCALE_KEYS, m
            assert m["verified"] is False, m
            out["scale_correction"] = m["scale_correction"]
        return out
    if keys == SOL_METRIC_KEYS:
        # value_m is stored rounded to 4 decimals; value_cm came from the unrounded distance
        assert abs(m["value_cm"] - m["value_m"] * 100) <= 0.5 + 1e-9, m
        return {"kind": m["kind"], "value": m["value_cm"], "unit": "cm", "interval": m["interval_cm"],
                "verified": m["metric_verified"], "quality": m["quality"], "scale_correction": None}
    raise ValueError(f"unknown metric schema: {sorted(keys)}")


def episode_camera(name, ep):
    if name == "droid":
        key = ep["video"].split("/")[2]
        assert key in DATASETS["droid"]["video_keys"], ep["video"]
        assert ep["runtime_camera_order"][0] == key.removeprefix("observation.images."), ep["episode_id"]
        return key
    (key,) = DATASETS[name]["video_keys"]
    assert ep["video"].split("/")[2] == key, ep["video"]
    return key


def merge_pools(name):
    """episode_id -> {"episode": first pool's record, "qa": [(pool_tag, qa), ...]}"""
    merged = {}
    for tag, pool in DATASETS[name]["pools"]:
        for ep in load_jsonl(f"{pool}/episodes.jsonl"):
            qas = [(tag, q) for fam in ("qa_2_1", "qa_2_2") for q in ep[fam]]
            if ep["episode_id"] not in merged:
                merged[ep["episode_id"]] = {"episode": ep, "qa": qas}
                continue
            base = merged[ep["episode_id"]]
            assert base["episode"]["episode_length"] == ep["episode_length"]
            assert base["episode"]["original_instruction"] == ep["original_instruction"]
            have = {q["id"] for _, q in base["qa"]}
            assert not have & {q["id"] for _, q in qas}, ("qa id collision", ep["episode_id"])
            base["qa"].extend(qas)
    for tag, pool in DATASETS[name]["pools"][1:]:
        ids = {e["episode_id"] for e in load_jsonl(f"{pool}/episodes.jsonl")}
        first = {e["episode_id"] for e in load_jsonl(f"{DATASETS[name]['pools'][0][1]}/episodes.jsonl")}
        assert ids <= first, f"{tag} pool has episodes outside the spatial pool"
    return merged


# --------------------------------------------------------------------------- per-episode worker
_W = {}


def _init_worker(name, out_root, features, fps):
    from lerobot.datasets.utils import get_hf_features_from_features  # noqa: lerobot 0.3.3
    feats = {k: {**v, "shape": tuple(v["shape"])} for k, v in features.items()}
    _W.update(name=name, out_root=Path(out_root), features=feats, fps=fps,
              hf_features=get_hf_features_from_features(feats), cfg=DATASETS[name])


def _decode_check(path, length, fps, shape_hw):
    """Decode every frame; check count, size and timestamps; return frames sampled as lerobot does."""
    import av
    from lerobot.datasets.compute_stats import auto_downsample_height_width, sample_indices
    want = sample_indices(length)
    want_set = set(want)
    picked = {}
    n = 0
    with av.open(str(path)) as cont:
        stream = cont.streams.video[0]
        for n, frame in enumerate(cont.decode(stream)):
            if abs(float(frame.time) - n / fps) > 1e-3:
                raise AssertionError(f"{path}: frame {n} time {frame.time} != {n / fps}")
            if n in want_set:
                arr = frame.to_ndarray(format="rgb24")
                if arr.shape[:2] != tuple(shape_hw):
                    raise AssertionError(f"{path}: frame shape {arr.shape} != {shape_hw}")
                picked[n] = auto_downsample_height_width(arr.transpose(2, 0, 1))
    if n + 1 != length:
        raise AssertionError(f"{path}: decoded {n + 1} frames, expected {length}")
    return np.stack([picked[i] for i in want])


def export_episode(job):
    import datasets
    import pyarrow.parquet as pq
    from lerobot.datasets.compute_stats import get_feature_stats
    from lerobot.datasets.utils import serialize_dict

    cfg, out, feats, fps = _W["cfg"], _W["out_root"], _W["features"], _W["fps"]
    src_ep, new_ep, start, length = job["src_ep"], job["new_ep"], job["start"], job["length"]
    src_chunk, new_chunk = src_ep // 1000, new_ep // 1000
    src_root = Path(cfg["source_root"])

    t = pq.read_table(src_root / f"data/chunk-{src_chunk:03d}/episode_{src_ep:06d}.parquet").to_pydict()
    n = len(t["frame_index"])
    assert n == length, (src_ep, n, length)
    assert t["frame_index"] == list(range(n)), src_ep
    assert set(t["episode_index"]) == {src_ep}, src_ep
    assert len(set(t["task_index"])) == 1 and job["src_task_index"] == t["task_index"][0], src_ep
    ts = np.asarray(t["timestamp"], dtype=np.float64)
    assert np.abs(ts - np.arange(n) / fps).max() < 1e-4, src_ep

    cols = {
        "observation.state": np.asarray(t["observation.state"], dtype=np.float32),
        "action": np.asarray(t["action"], dtype=np.float32),
        "timestamp": np.asarray(t["timestamp"], dtype=np.float32),
        "frame_index": np.arange(n, dtype=np.int64),
        "episode_index": np.full(n, new_ep, dtype=np.int64),
        "index": np.arange(start, start + n, dtype=np.int64),
        "task_index": np.full(n, job["task_index"], dtype=np.int64),
    }
    if cfg["carry_columns"]:
        for c in cfg["carry_columns"]:
            cols[c] = np.asarray(t[c], dtype=np.int64)
        assert set(cols["source_episode_index"].tolist()) == {job["source_episode_index"]}, src_ep
        assert (cols["source_frame_index"] == 3 * np.arange(n)).all(), src_ep  # 15 Hz -> 5 Hz, phase 0
    else:
        cols["source_episode_index"] = np.full(n, src_ep, dtype=np.int64)
    assert cols["observation.state"].shape == (n, feats["observation.state"]["shape"][0])
    assert cols["action"].shape == (n, feats["action"]["shape"][0])
    numeric = [k for k, v in feats.items() if v["dtype"] != "video"]
    assert set(cols) == set(numeric), (sorted(cols), sorted(numeric))

    data_path = out / f"data/chunk-{new_chunk:03d}/episode_{new_ep:06d}.parquet"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    datasets.Dataset.from_dict({k: cols[k] for k in _W["hf_features"]}, features=_W["hf_features"],
                               split="train").to_parquet(str(data_path))

    stats = {}
    for k in numeric:
        stats[k] = get_feature_stats(cols[k], axis=0, keepdims=cols[k].ndim == 1)

    video_sha = {}
    for key in cfg["video_keys"]:
        src = src_root / f"videos/chunk-{src_chunk:03d}/{key}/episode_{src_ep:06d}.mp4"
        dst = out / f"videos/chunk-{new_chunk:03d}/{key}/episode_{new_ep:06d}.mp4"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        s_src, s_dst = sha256_file(src), sha256_file(dst)
        assert s_src == s_dst, (src, dst)
        video_sha[key] = s_dst
        imgs = _decode_check(dst, n, fps, feats[key]["shape"][:2])
        st = get_feature_stats(imgs, axis=(0, 2, 3), keepdims=True)
        stats[key] = {k: v if k == "count" else np.squeeze(v / 255.0, axis=0) for k, v in st.items()}
        assert stats[key]["mean"].shape == (3, 1, 1)

    return {"new_ep": new_ep, "src_ep": src_ep, "length": n, "stats": serialize_dict(stats),
            "video_sha256": video_sha,
            "parquet_sha256": sha256_file(data_path)}


# --------------------------------------------------------------------------- dataset build
def build(name, out_parent, build_dir, workers, limit=None):
    cfg = DATASETS[name]
    out_root = Path(out_parent) / cfg["repo_name"]
    if out_root.exists():
        sys.exit(f"refusing to overwrite {out_root}")
    t0 = time.time()
    src_root = Path(cfg["source_root"])
    src_info = json.load(open(src_root / "meta/info.json"))
    src_eps = {e["episode_index"]: e for e in load_jsonl(src_root / "meta/episodes.jsonl")}
    src_tasks = {t["task_index"]: t["task"] for t in load_jsonl(src_root / "meta/tasks.jsonl")}
    src_task_index = {v: k for k, v in src_tasks.items()}
    assert len(src_task_index) == len(src_tasks), "duplicate task strings upstream"
    fps = src_info["fps"]
    assert float(fps).is_integer()
    fps = int(fps)

    merged = merge_pools(name)
    order = sorted(merged)
    if limit:
        order = order[:limit]
    print(f"[{name}] {len(order)} episodes, {sum(len(merged[ep]['qa']) for ep in order)} QA", flush=True)

    # features: kept cameras + numeric columns
    features = {}
    for key in cfg["video_keys"]:
        features[key] = src_info["features"][key]
    for key in ("observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index"):
        features[key] = src_info["features"][key]
    features["source_episode_index"] = {"dtype": "int64", "shape": [1], "names": None}
    if "source_frame_index" in cfg["carry_columns"]:
        features["source_frame_index"] = {"dtype": "int64", "shape": [1], "names": None}

    # tasks, global indices, jobs
    tasks, task_of = [], {}
    jobs, start = [], 0
    episodes_meta, ann_eps, qa_rows = [], [], []
    for new_ep, src_ep in enumerate(order):
        ep = merged[src_ep]["episode"]
        meta = src_eps[src_ep]
        assert meta["length"] == ep["episode_length"], src_ep
        assert len(meta["tasks"]) == 1, src_ep
        task = meta["tasks"][0]
        if task not in task_of:
            task_of[task] = len(tasks)
            tasks.append(task)
        if name == "droid":
            source_episode_index = meta["source_episode_index"]
        else:
            source_episode_index = src_ep
        jobs.append({"src_ep": src_ep, "new_ep": new_ep, "start": start, "length": meta["length"],
                     "task_index": task_of[task], "src_task_index": src_task_index[task],
                     "source_episode_index": source_episode_index})
        start += meta["length"]
        episodes_meta.append({"episode_index": new_ep, "tasks": [task], "length": meta["length"],
                              "source_episode_index": source_episode_index})
        camera = episode_camera(name, ep)
        fr = ep["frames"]
        fam = Counter()
        for tag, q in merged[src_ep]["qa"]:
            assert q.get("accepted") is True
            assert all(0 <= i < meta["length"] for i in q["frame_indices"]), (src_ep, q["id"])
            fam[q["family"]] += 1
            row = {"uid": f"{name}:{new_ep:06d}:{q['id']}", "episode_index": new_ep,
                   "source_episode_index": source_episode_index}
            row.update({k: q[k] for k in QA_COPY})
            row.update({"camera": camera, "frame_indices": q["frame_indices"], "question": q["question"],
                        "options": q["options"], "answer": q["answer"],
                        "training_question": q["training_question"], "metric": release_metric(q["metric"])})
            qa_rows.append(row)
        ann_eps.append({"episode_index": new_ep, "source_episode_index": source_episode_index,
                        "instruction": ep["original_instruction"], "length": meta["length"], "camera": camera,
                        "keyframes": {"before": fr["before"], "middle": fr["midpoint_auxiliary"],
                                      "after": fr["after"]},
                        "num_qa": {"2.1": fam.get("2.1", 0), "2.2": fam.get("2.2", 0)}})

    out_root.mkdir(parents=True)
    with Pool(workers, initializer=_init_worker, initargs=(name, str(out_root), features, fps)) as pool:
        results = []
        for i, r in enumerate(pool.imap(export_episode, jobs, chunksize=8)):
            results.append(r)
            if (i + 1) % 2000 == 0 or i + 1 == len(jobs):
                print(f"[{name}] {i + 1}/{len(jobs)} episodes ({time.time() - t0:.0f}s)", flush=True)
    assert [r["new_ep"] for r in results] == list(range(len(jobs)))

    # video info: from the copied first episode, checked against upstream metadata
    from lerobot.datasets.video_utils import get_video_info
    for key in cfg["video_keys"]:
        probed = get_video_info(out_root / f"videos/chunk-000/{key}/episode_000000.mp4")
        upstream = features[key].get("info", {})
        for k, v in probed.items():
            if k in upstream:
                assert upstream[k] == v, (key, k, upstream[k], v)
        features[key] = {**features[key], "info": {**upstream, **probed}}

    n_eps = len(jobs)
    info = {
        "codebase_version": "v2.1",
        "robot_type": src_info["robot_type"],
        "total_episodes": n_eps,
        "total_frames": start,
        "total_tasks": len(tasks),
        "total_videos": n_eps * len(cfg["video_keys"]),
        "total_chunks": math.ceil(n_eps / 1000),
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{n_eps}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (out_root / "meta").mkdir()
    with open(out_root / "meta/info.json", "w") as f:
        json.dump(info, f, indent=4, ensure_ascii=False)
    write_jsonl(episodes_meta, out_root / "meta/episodes.jsonl")
    write_jsonl([{"task_index": i, "task": t} for i, t in enumerate(tasks)], out_root / "meta/tasks.jsonl")
    write_jsonl([{"episode_index": r["new_ep"], "stats": r["stats"]} for r in results],
                out_root / "meta/episodes_stats.jsonl")
    (out_root / "annotations").mkdir()
    write_jsonl(qa_rows, out_root / "annotations/spatial_qa.jsonl")
    write_jsonl(ann_eps, out_root / "annotations/episodes.jsonl")

    bdir = Path(build_dir) / cfg["repo_name"]
    bdir.mkdir(parents=True, exist_ok=True)
    write_jsonl([{k: r[k] for k in ("new_ep", "src_ep", "length", "video_sha256", "parquet_sha256")}
                 for r in results], bdir / "v21_episode_receipts.jsonl")
    summary = {
        "dataset": name, "repo_name": cfg["repo_name"], "codebase_version": "v2.1",
        "source_root": cfg["source_root"],
        "pools": [{"tag": tag, "path": p, "episodes_sha256": sha256_file(f"{p}/episodes.jsonl")}
                  for tag, p in cfg["pools"]],
        "episodes": n_eps, "frames": start, "tasks": len(tasks), "qa": len(qa_rows),
        "qa_by_family": dict(Counter(r["family"] for r in qa_rows)),
        "qa_by_pool": dict(Counter(tag for ep in order for tag, _ in merged[ep]["qa"])),
        "video_keys": cfg["video_keys"], "seconds": round(time.time() - t0, 1),
    }
    json.dump(summary, open(bdir / "v21_build_summary.json", "w"), indent=2)
    print(f"[{name}] done: {json.dumps(summary)}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="parent dir; one LeRobot root per dataset is created in it")
    ap.add_argument("--build-dir", required=True, help="receipts / summaries (not part of the release)")
    ap.add_argument("--sources", type=Path, required=True, help="JSON keyed by dataset with root and pool paths")
    ap.add_argument("--expected-qa", type=int, help="Optional exact total across all selected pools")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--limit", type=int, default=None, help="first N episodes only (trial runs)")
    args = ap.parse_args()
    sources = json.loads(args.sources.read_text())
    if not sources or not sources.keys() <= DATASETS.keys():
        ap.error("Select bridge, fractal and/or droid")
    for name, spec in sources.items():
        if set(spec) - {"root", "spatial", "action_decision"} or ("action_decision" in spec and name != "fractal"):
            ap.error(f"Unexpected source key for {name}")
        def resolve(key):
            return str((args.sources.parent / os.path.expandvars(spec[key])).expanduser().resolve(strict=True))
        DATASETS[name]["source_root"] = resolve("root")
        DATASETS[name]["pools"] = [("spatial", resolve("spatial"))]
        if "action_decision" in spec:
            DATASETS[name]["pools"].append(("action_decision", resolve("action_decision")))
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        ap.error("--workers and --limit must be positive")
    import lerobot.datasets.lerobot_dataset as lds
    assert lds.CODEBASE_VERSION == "v2.1", "run with lerobot==0.3.3"
    summaries = [build(n, args.out, args.build_dir, args.workers, args.limit) for n in sources]
    total = sum(s["qa"] for s in summaries)
    if args.expected_qa is not None and args.expected_qa != total:
        raise ValueError(f"Expected {args.expected_qa} questions, got {total}")
    print("total QA", total)


if __name__ == "__main__":
    main()
