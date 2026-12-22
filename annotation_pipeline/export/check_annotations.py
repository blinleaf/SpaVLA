"""Compare normalized pools to every released QA, without decoding videos."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

from build_lerobot_v21 import DATASETS, QA_COPY, episode_camera, merge_pools, release_metric


def verify(dataset, sources, spec, release):
    def resolve(key):
        return sources.parent / os.path.expandvars(spec[key])

    cfg = DATASETS[dataset]
    cfg["pools"] = [(key, resolve(key)) for key in ("spatial", "action_decision") if key in spec]
    merged = merge_pools(dataset)
    ann = release / cfg["repo_name"] / "annotations"
    if dataset == "droid":
        with (resolve("root") / "meta/episodes.jsonl").open() as rows:
            ids = {r["episode_index"]: r["source_episode_index"] for r in map(json.loads, rows)}
    total = 0
    with (ann / "episodes.jsonl").open() as e, (ann / "spatial_qa.jsonl").open() as q:
        episodes, questions = map(json.loads, e), map(json.loads, q)
        for index, src in enumerate(sorted(merged)):
            base = merged[src]["episode"]
            camera = episode_camera(dataset, base)
            key = ids[src] if dataset == "droid" else src
            counts = Counter()
            for _, item in merged[src]["qa"]:
                expected = {k: item[k] for k in (*QA_COPY, "frame_indices", "question",
                                                 "options", "answer", "training_question")}
                expected.update(uid=f"{dataset}:{index:06d}:{item['id']}", episode_index=index,
                                source_episode_index=key, camera=camera, metric=release_metric(item["metric"]))
                actual = next(questions, {})
                if actual != expected:
                    diff = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
                    raise ValueError(f"{expected['uid']} differs in {diff}")
                counts[item["family"]] += 1
                total += 1
            frames = base["frames"]
            row = dict(episode_index=index, source_episode_index=key,
                       instruction=base["original_instruction"], length=base["episode_length"],
                       camera=camera, keyframes=dict(before=frames["before"], middle=frames["midpoint_auxiliary"],
                                                     after=frames["after"]),
                       num_qa={k: counts[k] for k in ("2.1", "2.2")})
            if next(episodes, None) != row:
                raise ValueError(f"{dataset} episode {index} differs")
        if next(questions, None) is not None or next(episodes, None) is not None:
            raise ValueError(f"{dataset} extra rows in release")
    print(f"{dataset}  {len(merged)} episodes  {total} questions matched", flush=True)
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--release", type=Path, required=True)
    args = p.parse_args()
    specs = json.loads(args.sources.read_text())
    print(sum(verify(k, args.sources, v, args.release) for k, v in specs.items()), "questions matched")
