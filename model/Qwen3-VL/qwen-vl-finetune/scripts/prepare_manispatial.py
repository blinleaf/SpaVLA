"""Create a writable SpaVLA training view of local ManiSpatial-565K exports."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import yaml


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "manispatial"
FAMILIES = {"2.1": "qa_2_1", "2.2": "qa_2_2"}


def read_rows(path):
    with path.open(encoding="utf-8") as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def convert_annotations(root, output, cameras, expected):
    """Join the public, ordered JSONL streams without loading all questions into RAM."""
    ann = root / "annotations"
    questions = read_rows(ann / "spatial_qa.jsonl")
    question = next(questions, None)
    episode_count = qa_count = 0
    with output.open("w", encoding="utf-8") as dst:
        for ep in read_rows(ann / "episodes.jsonl"):
            idx = ep["episode_index"]
            if idx != episode_count or ep["camera"] not in cameras or ep["length"] <= 0:
                raise ValueError(f"{root.name} has invalid episode metadata at row {episode_count}")
            first = cameras[ep["camera"]]
            row = dict(
                schema_version="robot_spatial_episode_v1",
                dataset=root.name,
                episode_id=idx,
                episode_length=ep["length"],
                original_instruction=ep["instruction"],
                runtime_camera_order=[first] + [key for key in cameras.values() if key != first],
                qa_2_1=[], qa_2_2=[],
            )
            seen = set()
            while question is not None and question["episode_index"] == idx:
                q = question
                if (q["family"] not in FAMILIES or q["camera"] != ep["camera"]
                        or q["source_episode_index"] != ep["source_episode_index"]
                        or q["uid"] in seen or not q["training_question"].strip()
                        or not q["answer"].strip() or q.get("accepted", True) is not True
                        or any(not 0 <= frame < ep["length"] for frame in q["frame_indices"])):
                    raise ValueError(f"Invalid QA in {root.name} episode {idx}: {q.get('uid')}")
                seen.add(q["uid"])
                # The public export contains accepted QA only. Keep all fields used by the router.
                item = {key: q[key] for key in ("id", "family", "frame_indices", "training_question", "answer")}
                item["accepted"] = True
                row[FAMILIES[q["family"]]].append(item)
                qa_count += 1
                question = next(questions, None)
            if not seen or any(len(row[key]) != ep["num_qa"][family] for family, key in FAMILIES.items()):
                raise ValueError(f"QA count mismatch for {root.name} episode {idx}")
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
            episode_count += 1
    if question is not None or episode_count != expected:
        raise ValueError(f"Episode and QA streams do not match {root.name}")
    return episode_count, qa_count


def prepare(source, output, robots):
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    cfg = yaml.safe_load((CONFIG / "template.yaml").read_text())
    cfg.update(data_root_dir=str(output), ann_root_dir=str(output))
    cfg["datasets"] = [ds for ds in cfg["datasets"] if ds["name"].split("-")[-1] in robots]
    if not cfg["datasets"]:
        raise ValueError("Select at least one dataset")
    output.parent.mkdir(parents=True, exist_ok=True)
    versions = set()
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        for ds in cfg["datasets"]:
            name = ds["name"]
            robot = name.split("-")[-1]
            root, target = source / name, Path(tmp) / name
            info = json.loads((root / "meta/info.json").read_text())
            versions.add(info["codebase_version"])
            if len(versions) != 1 or not versions <= {"v2.1", "v3.0"}:
                raise ValueError("Use a single LeRobot version (v2.1 or v3.0) for all selected datasets")
            modality = CONFIG / f"{robot}_modality.json"
            video = json.loads(modality.read_text())["video"]
            cameras = {spec["original_key"]: key for key, spec in video.items()}
            features = info["features"]
            if (not cameras.keys() <= features.keys() or features["action"]["shape"] != [7]
                    or features["observation.state"]["shape"] != [8]
                    or info["fps"] != ds["action_semantics"]["control_frequency_hz"]):
                raise ValueError(f"Unexpected camera, feature shape or frame rate in {root}")
            meta = target / "meta"
            meta.mkdir(parents=True)
            for folder in ("videos", "data"):
                (target / folder).symlink_to((root / folder).resolve(strict=True), target_is_directory=True)
            # Metadata files stay read-only in the source. Step caches belong to the new view.
            files = ["info.json", "tasks.parquet", "episodes"] if "v3.0" in versions else [
                "info.json", "tasks.jsonl", "episodes.jsonl"
            ]
            for f in files:
                src = (root / "meta" / f).resolve(strict=True)
                (meta / f).symlink_to(src, target_is_directory=src.is_dir())
            shutil.copyfile(modality, meta / "modality.json")
            shutil.copyfile(CONFIG / f"{robot}_training_stats.json", meta / "stats_gr00t.json")
            n, m = convert_annotations(root, target / "spatial.jsonl", cameras, info["total_episodes"])
            print(f"{name}: {n} episodes, {m} questions", flush=True)
        # The v2 reader also handles v2.1's per-episode layout.
        cfg["lerobot_version"] = "v3.0" if "v3.0" in versions else "v2.0"
        (Path(tmp) / "train.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        Path(tmp).rename(output)
    print(output / "train.yaml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Parent of ManiSpatial-565K-* directories")
    parser.add_argument("--output", required=True, type=Path, help="New local training directory")
    choices = ("bridge", "fractal", "droid")
    parser.add_argument("--robots", nargs="+", choices=choices, default=choices)
    args = parser.parse_args()
    prepare(args.source, args.output, args.robots)
