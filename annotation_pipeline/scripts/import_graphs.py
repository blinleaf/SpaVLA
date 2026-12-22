"""Materialize complete scene graph pairs from an archive or inference directory."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

NAME = re.compile(r"episode_(\d{6})_(annotation\.json|hybrid_scene_graph_masks\.npz)")


def materialize(source: Path, output: Path, episodes=None):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    wanted = set(episodes) if episodes is not None else None
    with (nullcontext(None) if source.is_dir() else ZipFile(source)) as archive:
        paths = archive.namelist() if archive else source.rglob("episode_*")
        groups = {}
        for path in paths:
            name = PurePosixPath(path).name
            match = NAME.fullmatch(name)
            if not match:
                continue
            idx = int(match[1])
            if wanted is not None and idx not in wanted:
                continue
            folder = "annotations" if name.endswith(".json") else "masks"
            group = groups.setdefault(idx, {})
            if folder in group:
                raise ValueError(f"Ambiguous {name} in {source}")
            group[folder] = path
        missing = sorted((wanted if wanted is not None else groups.keys()) -
                         {idx for idx, pair in groups.items() if len(pair) == 2})
        rejected = []
        if wanted is None:
            for idx in missing:
                path = groups[idx].get("annotations")
                if path:
                    with (archive.open(path) if archive else path.open("rb")) as src:
                        if json.load(src).get("success") is False:
                            rejected.append(idx)
                            del groups[idx]
            missing = sorted(set(missing) - set(rejected))
        if missing or not groups:
            raise ValueError(f"Missing graph or mask pair in {source}, first ids {missing[:10]}")
        with TemporaryDirectory(dir=output.parent) as temp:
            root = Path(temp)
            for folder in ("annotations", "masks"):
                (root / folder).mkdir()
            for idx, pair in sorted(groups.items()):
                for folder, path in pair.items():
                    target = root / folder / PurePosixPath(path).name
                    with (archive.open(path) if archive else path.open("rb")) as src, target.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                    if not target.stat().st_size:
                        raise ValueError(f"Empty artifact {path}")
            report = dict(source=source.name, pairs=len(groups), episode_ids=sorted(groups), rejected=rejected)
            (root / "index.json").write_text(json.dumps(report) + "\n")
            root.rename(output)
    print(f"{output}  {len(groups)} graph / mask pairs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true")
    scope.add_argument("--episodes", type=lambda s: [int(v) for v in s.split(",")])
    args = parser.parse_args()
    materialize(args.source, args.output, args.episodes)
