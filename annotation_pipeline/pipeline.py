"""ManiSpatial annotation, normalization and verified LeRobot export."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.import_graphs import materialize

ROOT = Path(__file__).resolve().parent
DATASETS = ("bridge", "fractal", "droid")


def pack(run, output, dataset):
    """Keep the matching full records needed for unrounded distance calibration."""
    if output.exists():
        raise FileExistsError(output)
    files = sorted((run / "annotations" / dataset).glob("episode_*_spatial_qa.json"))
    if not files:
        raise ValueError(f"No delivery records for {dataset} under {run}")
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "delivery.zip"
        with ZipFile(target, "x", compression=ZIP_DEFLATED) as z:
            for path in files:
                obj = json.loads(path.read_text())
                idx = obj["episode_idx"]
                stem = f"episode_{idx:06d}_spatial_qa"
                raw = run / "instructions" / dataset / (stem + "_v4.json")
                full = json.loads(raw.read_text())
                key = f"{dataset}:{idx}"
                if path.stem != stem or obj["episode_key"] != key or full["episode_key"] != key:
                    raise ValueError(f"Delivery identity mismatch at {path}")
                count += int(obj.get("success") is True)
                for f in (path, raw):
                    z.write(f, "delivery/" + f.relative_to(run).as_posix())
        if count == 0:
            raise ValueError("No successful annotations in run")
        target.rename(output)
    print(f"{output}  {count}/{len(files)} successful episodes")


def annotate(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.tag) or args.tag == "latest":
        raise ValueError("Use a simple run name other than latest")
    if args.workers < 1:
        raise ValueError("workers must be positive")
    online = args.command == "annotate"
    cmd = [sys.executable, "-m", "src", "run", "--profile", "spatial-qa-v4",
           "--config", str(args.config.resolve(strict=True)), "--no-translate",
           "--run-tag", args.tag, "--workers", str(args.workers)]
    if args.episodes_file:
        cmd.extend(["--episodes-file", str(args.episodes_file.resolve(strict=True))])
    else:
        cmd.extend(["--episodes", args.episodes])
    if args.strict_validation:
        cmd.append("--strict-validation")
    if online:
        for var in ("SPATIAL_QA_API_BASE_URL", "SPATIAL_QA_MODEL", "SPATIAL_QA_API_KEY"):
            if not os.getenv(var):
                raise ValueError(f"Set {var} before online annotation")
        cmd.extend(["--provider", "openai-compatible"])
    else:
        cmd.append("--dry-run")
    env = dict(os.environ, SPATIAL_QA_V4_OUTPUT_ROOT=str(args.output.resolve() / args.command))
    subprocess.run(cmd, check=True, env=env, cwd=ROOT / "qa")


def pool(args):
    common = ["--dataset-root", str(args.root.resolve(strict=True))]
    archives = [str(path.resolve(strict=True)) for path in args.archive]
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    kind = args.dataset

    def execute(name, *params):
        subprocess.run([sys.executable, "-m", "scripts.data." + name, *params], check=True, cwd=ROOT)

    if kind in ("droid", "fractal_sol"):
        if len(archives) != 1 or args.distance_mode:
            raise ValueError(f"{kind} needs one archive and no distance correction option")
        execute("prepare_droid_and_fractal_sol", "--kind", kind, "--archive", archives[0],
                *common, "--output", output)
        return
    if not args.distance_mode:
        raise ValueError("Select --distance-mode raw-da3 or calibrated for Bridge and Fractal")
    raw = output.with_name(output.name + ".raw") if args.distance_mode == "raw-da3" else output
    key = "image_0" if kind == "bridge" else "image"
    execute("merge_robot_spatial_deliveries", "--source-dataset", kind, *common,
            "--video-key", "observation.images." + key, "--output", raw,
            *(v for path in archives for v in ["--archive", path]))
    if raw != output:
        execute("rescale_metric_fx300", "--dataset", kind, "--input", raw, "--output", output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import-graphs", help="Read complete pairs from a ZIP or a directory")
    imp.add_argument("source", type=Path)
    imp.add_argument("output", type=Path)
    scope = imp.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true")
    scope.add_argument("--episodes", type=lambda s: [int(x) for x in s.split(",")])
    for name, help_text in (("plan", "Render prompts and images locally"),
                            ("annotate", "Send prompts and images to the configured model")):
        task = sub.add_parser(name, help=help_text)
        task.add_argument("--config", type=Path, required=True)
        task.add_argument("--output", type=Path, required=True)
        task.add_argument("--tag", required=True)
        task.add_argument("--workers", type=int, default=2)
        task.add_argument("--strict-validation", action="store_true")
        scope = task.add_mutually_exclusive_group(required=True)
        scope.add_argument("--episodes")
        scope.add_argument("--episodes-file", type=Path)
    archive = sub.add_parser("pack", help="Pair delivery and instruction records")
    archive.add_argument("dataset", choices=DATASETS)
    archive.add_argument("run", type=Path)
    archive.add_argument("output", type=Path)
    normalize = sub.add_parser("pool", help="Normalize delivery ZIPs and verify episode alignment")
    normalize.add_argument("dataset", choices=(*DATASETS, "fractal_sol"))
    normalize.add_argument("--root", required=True, type=Path)
    normalize.add_argument("--archive", required=True, nargs="+", type=Path)
    normalize.add_argument("--output", required=True, type=Path)
    normalize.add_argument("--distance-mode", choices=("raw-da3", "calibrated"))
    sub.add_parser("export", help="Build and check LeRobot v2.1 and v3.0")
    if sys.argv[1:2] == ["export"]:
        subprocess.run([sys.executable, str(ROOT / "export/run.py"), *sys.argv[2:]], check=True)
        return
    args = p.parse_args()
    if args.command == "import-graphs":
        materialize(args.source, args.output, args.episodes)
    elif args.command in ("plan", "annotate"):
        annotate(args)
    elif args.command == "pack":
        pack(args.run, args.output, args.dataset)
    elif args.command == "pool":
        pool(args)


if __name__ == "__main__":
    main()
