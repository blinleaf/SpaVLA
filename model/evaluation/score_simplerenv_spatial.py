#!/usr/bin/env python3
"""Compute success rates from SimplerEnv-Spatial episode records."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

SREF = ('move_ordinal', 'move_ordinal_lemon_pepsi_real_overlay__vm24', 'pick_ordinal',
        'pick_distance_pear_sponge_sim_background_1__va24', 'pick_distance_rank_pear__va24',
        'move_ordinal_pear_sponge_sim_background_1__va24', 'pick_ordinal_lemon_pepsi__va24',
        'move_ordinal_vegetables', 'pick_relative_cubes', 'open_ordinal_drawer')
SRSN = ('pick_camera_rotation', 'move_direction_metric', 'pick_direction_metric', 'move_direction_metric_fruits',
        'pick_viewpoint_pear__va24', 'pick_viewpoint_lemon__va24', 'pick_metric_pear__va24',
        'move_compass_lemon__va24', 'pick_direction_metric_pear__va24', 'move_compass_apple__va24')
SEEDS = (20260810, 20260922, 20261022)
EPISODES = 24


def episode_success(episode):
    if episode.get("failure_reason"):
        return False
    value = (episode.get("metrics") or {}).get("success", episode.get("success"))
    if type(value) is not bool:
        raise ValueError("Missing or invalid boolean success flag")
    if "success" in episode and episode["success"] is not value:
        raise ValueError("Inconsistent success flags")
    return value


def load(dirs):
    runs = defaultdict(dict)
    policies = set()
    for folder in dirs:
        paths = sorted(Path(folder).rglob("*_aggregate.json"))
        if not paths:
            raise ValueError(f"No task records in {folder}")
        for path in paths:
            data = json.loads(path.read_text())
            cfg = data["config"]
            task = cfg["subname"]
            seed = cfg.get("params", {}).get("seed", cfg.get("seed"))
            if task not in SREF + SRSN or seed not in SEEDS or cfg.get("seed", seed) != seed:
                raise ValueError(f"Unexpected task or seed in {path}")
            if cfg.get("max_episode_steps", 120) != 120:
                raise ValueError(f"Cannot score a changed episode horizon: {path}")
            policies.add(cfg.get("policy"))
            if len(policies) > 1:
                raise ValueError("Different policies in the same result set")
            ids = runs[task].setdefault(seed, {})
            for batch in data["tasks"]:
                for episode in batch["episodes"]:
                    idx = episode["episode_id"]
                    if type(idx) is not int or not 0 <= idx < EPISODES:
                        raise ValueError(f"Invalid episode ID in {path}")
                    if idx in ids:
                        raise ValueError(f"Duplicate {task}, seed {seed}, episode {idx}")
                    if episode.get("seed", seed + idx) != seed + idx:
                        raise ValueError(f"Unexpected episode seed in {path}")
                    ids[idx] = episode_success(episode)
    return runs


def score(runs, allow_incomplete=False):
    missing, rates = [], {}
    for task in SREF + SRSN:
        results = []
        for seed in SEEDS:
            records = runs.get(task, {}).get(seed, {})
            if len(records) != EPISODES:
                missing.append(f"{task} seed {seed}: {len(records)}/{EPISODES} episodes")
            results.extend(records.values())
        if not results:
            raise ValueError(f"No trials for {task}")
        rates[task] = sum(results) / len(results)
    if missing and not allow_incomplete:
        raise ValueError("Incomplete results:\n" + "\n".join(missing))
    return {
        "SRef": statistics.mean(rates[t] for t in SREF),
        "SRsn": statistics.mean(rates[t] for t in SRSN),
        "Avg": statistics.mean(rates.values()),
        "tasks": rates,
        "incomplete": missing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", nargs="+", type=Path)
    parser.add_argument("--json", type=Path, help="Save the score report")
    parser.add_argument("--allow-incomplete", action="store_true", help="Preview full-length trials for all tasks")
    args = parser.parse_args()
    try:
        runs = load(args.dirs)
        report = score(runs, args.allow_incomplete)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
    for name, tasks in (("SRef", SREF), ("SRsn", SRSN)):
        for task in tasks:
            values = [v for group in runs[task].values() for v in group.values()]
            print(f"{name:5s} {task:52s} {sum(values):3d}/{len(values):<3d} {report['tasks'][task]*100:6.1f}")
    label = "INCOMPLETE  " if report["incomplete"] else ""
    print(label + "  ".join(f"{k} {100 * report[k]:.2f}" for k in ("SRef", "SRsn", "Avg")))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
