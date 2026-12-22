"""Produce and validate both LeRobot layouts using isolated Python environments."""
import argparse
import json
import os
from pathlib import Path
from subprocess import run

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    p.add_argument("--expected-qa", type=int)
    args = p.parse_args()
    sources = json.loads(args.sources.read_text())
    py21, py30 = [os.environ[k] for k in ("PY21", "PY30")]
    out = args.output.resolve()
    if out.exists():
        p.error(f"Refusing to overwrite {out}")
    if not all(Path(x).is_file() for x in (py21, py30)):
        p.error("Set PY21 and PY30 to absolute Python executable paths")
    build = out / "build"

    def call(python, script, **options):
        cmd = [python, "-I", str(HERE / (script + ".py"))]
        for k, value in options.items():
            if value is not None:
                cmd.extend(["--" + k.replace("_", "-"), str(value)])
        run(cmd, check=True)

    call(py21, "build_lerobot_v21", sources=args.sources, out=out / "v2.1", build_dir=build,
         workers=args.workers, limit=args.limit, expected_qa=args.expected_qa)
    for dataset, spec in sources.items():
        name = "ManiSpatial-565K-" + dataset
        src = (args.sources.parent / os.path.expandvars(spec["root"])).resolve(strict=True)
        v21, v30 = [out / version / name for version in ("v2.1", "v3.0")]
        receipts = build / name / "v21_episode_receipts.jsonl"
        for version, python, root in (("v21", py21, v21), ("v30", py30, v30)):
            if version == "v30":
                call(py30, "convert_to_v30", src=v21, dst=v30)
            call(python, "validate_lerobot", root=root, source_root=src, receipts=receipts,
                 report=build / name / (version + "_validation.json"), video_backend="pyav",
                 qa_samples=1000, episode_samples=300)
        call(py30, "compare_v21_v30", v21=v21, v30=v30, report=build / name / "comparison.json")
    (out / "VALIDATED").write_text("\n".join(sources) + "\n")


if __name__ == "__main__":
    main()
