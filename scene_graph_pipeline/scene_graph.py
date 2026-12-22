"""Inspect local LeRobot inputs or compute metric scene graphs with running services."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from annotator.environment import DATA_PATHS, graph_path

ROOT = Path(__file__).resolve().parent


def episodes(value):
    ids = [int(x) for x in value.split(",")]
    if len(set(ids)) != len(ids) or min(ids) < 0:
        raise argparse.ArgumentTypeError("Use distinct non-negative episode IDs")
    return ids


def inspect(args):
    import numpy as np
    from annotator.datasets.lerobot.loader import LeRobotLoader
    from annotator.utils.object_list import load_episode_objects

    key = {"bridge": "image_0", "fractal": "image", "droid": "exterior_image_1_left"}[args.dataset]
    loader = LeRobotLoader(str(args.root), image_key="observation.images." + key, prefer_direct=True)
    loader.load()
    for index in args.episodes:
        meta = loader.get_episode_metadata(index)
        task, _ = loader.get_episode_instruction(index)
        count = 0
        for i, frame in enumerate(loader.iter_episode(index)):
            if i != frame["frame_index"] or frame["image"].width < 1:
                raise ValueError(f"Invalid frame {index}/{i}")
            for field in ("state", "action"):
                if field not in frame or not np.isfinite(frame[field]).all():
                    raise ValueError(f"Missing or nonfinite {field} at {index}/{i}")
            count += 1
        if not count or count != meta.get("length"):
            raise ValueError(f"Episode {index} has {count} frames, expected {meta.get('length')}")
        report = dict(dataset=args.dataset, episode=index, frames=count, instruction=task,
                      image=frame["image"].size, action_dim=frame["action"].size,
                      state_dim=frame["state"].size)
        if args.objects:
            entry = load_episode_objects(index, str(args.objects), dataset_name=args.dataset)
            if not entry or not entry.objects:
                raise ValueError(f"Missing object list for {args.dataset}:{index}")
            report.update(objects=entry.objects, target=entry.interaction_object)
        print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("inspect", "build"))
    p.add_argument("dataset", choices=("bridge", "fractal", "droid"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--objects", type=Path, help="Per-episode object names and interaction targets")
    p.add_argument("--episodes", type=episodes, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--backend", choices=("sam3.1", "grounded_sam2"), default="sam3.1")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.command == "inspect":
        inspect(args)
        return
    if not args.objects or not args.output:
        p.error("build requires --objects and --output")
    if args.output.exists():
        p.error("Choose a new output directory")
    env = os.environ.copy()
    for key in DATA_PATHS:
        value = graph_path(key)
        if value:
            env[f"SPAVLA_{key}"] = str(Path(value).expanduser().resolve())
    if args.dataset == "droid":
        for name in ("SPAVLA_DROID_CANDIDATE_MANIFEST", "SPAVLA_DROID_ROBOINTER_INDEX"):
            if not env.get(name) or not Path(env[name]).is_file():
                p.error(f"DROID requires {name}")
    env[f"SPAVLA_{args.dataset.upper()}_DATASET"] = str(args.root.resolve(strict=True))
    env["SPAVLA_OBJECT_LIST_PATH"] = str(args.objects.resolve(strict=True))
    env["SPAVLA_OUTPUT_ROOT"] = str(args.output.resolve())
    mask_mode = "sam31_every_frame" if args.backend == "sam3.1" else "keyframe_propagation"
    subprocess.run([sys.executable, "-m", "annotator.scripts.run_scene_graph_v3_bridge_eval",
                    "--dataset", args.dataset, "--episode-indices", ",".join(map(str, args.episodes)),
                    "--workers", str(args.workers), "--segmentation-backend", args.backend,
                    "--object-mask-mode", mask_mode, "--output-dir", str(args.output.resolve())],
                   env=env, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
