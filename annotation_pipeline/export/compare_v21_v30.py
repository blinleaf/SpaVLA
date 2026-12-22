#!/usr/bin/env python
"""Exhaustive v2.1 <-> v3.0 consistency check for one ManiSpatial-565K robot repo.

Every data row (all columns) must be identical; episode lengths, tasks and per-episode stats must match;
annotations must be byte-identical. Video frames are covered by validate_lerobot.py (pixel checks) and its
per-episode duration check.

  python compare_v21_v30.py --v21 <v2.1 root> --v30 <v3.0 root> --report <json>
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v21", required=True)
    ap.add_argument("--v30", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()
    a, b = Path(args.v21), Path(args.v30)

    da = pd.concat([pd.read_parquet(p) for p in sorted(a.glob("data/*/*.parquet"))], ignore_index=True)
    db = pd.concat([pd.read_parquet(p) for p in sorted(b.glob("data/*/*.parquet"))], ignore_index=True)
    assert list(da.columns) == list(db.columns), (list(da.columns), list(db.columns))
    assert len(da) == len(db)
    assert (db["index"].to_numpy() == np.arange(len(db))).all()
    for col in da.columns:
        x, y = da[col].to_numpy(), db[col].to_numpy()
        if x.dtype == object:
            x, y = np.stack(x), np.stack(y)
        assert x.dtype == y.dtype and np.array_equal(x, y), col

    ia, ib = json.load(open(a / "meta/info.json")), json.load(open(b / "meta/info.json"))
    for k in ("robot_type", "total_episodes", "total_frames", "total_tasks", "fps"):
        assert ia[k] == ib[k], k
    assert set(ia["features"]) == set(ib["features"])
    for k, v in ia["features"].items():
        w = ib["features"][k]
        assert (v["dtype"], list(v["shape"]), v.get("names")) == (w["dtype"], list(w["shape"]), w.get("names")), k

    tasks_a = {t["task_index"]: t["task"] for t in load_jsonl(a / "meta/tasks.jsonl")}
    tb = pd.read_parquet(b / "meta/tasks.parquet")
    tasks_b = dict(zip(tb["task_index"].tolist(), tb.index.tolist()))
    assert tasks_a == tasks_b

    ea = load_jsonl(a / "meta/episodes.jsonl")
    eb = pd.concat([pd.read_parquet(p) for p in sorted(b.glob("meta/episodes/*/*.parquet"))], ignore_index=True)
    assert eb["episode_index"].tolist() == [e["episode_index"] for e in ea]
    assert eb["length"].tolist() == [e["length"] for e in ea]
    assert eb["source_episode_index"].tolist() == [e["source_episode_index"] for e in ea]
    assert [list(t) for t in eb["tasks"]] == [e["tasks"] for e in ea]
    starts = np.cumsum([0] + [e["length"] for e in ea])[:-1]
    assert (eb["dataset_from_index"].to_numpy() == starts).all()

    def dense(x):  # parquet nested lists come back as object arrays of arrays
        if isinstance(x, np.ndarray) and x.dtype == object:
            return np.stack([dense(e) for e in x])
        return np.asarray(x, dtype=np.float64)

    sa = load_jsonl(a / "meta/episodes_stats.jsonl")
    worst = 0.0
    for i, s in enumerate(sa):
        for feat, st in s["stats"].items():
            for k, v in st.items():
                ref = np.asarray(v, dtype=np.float64)
                got = dense(eb[f"stats/{feat}/{k}"].iloc[i]).reshape(ref.shape)
                worst = max(worst, float(np.abs(got - ref).max()))
    assert worst < 1e-6, worst

    for name in ("spatial_qa.jsonl", "episodes.jsonl"):
        ha = hashlib.sha256((a / "annotations" / name).read_bytes()).hexdigest()
        hb = hashlib.sha256((b / "annotations" / name).read_bytes()).hexdigest()
        assert ha == hb, name

    rep = {"v21": str(a), "v30": str(b), "rows": len(da), "columns": list(da.columns),
           "episodes": len(ea), "tasks": len(tasks_a), "max_episode_stats_abs_diff": worst,
           "annotations_identical": True, "ok": True}
    json.dump(rep, open(args.report, "w"), indent=2)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
