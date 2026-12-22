"""Prepare episode object lists for new Bridge and Fractal recordings."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scene_graph import episodes
from annotator.datasets.lerobot.loader import LeRobotLoader

PROMPT = """Identify visible tabletop objects across the ordered frames of this robot episode.
Use short, distinct English noun phrases with colors and materials. Include the main support
surface and any container or appliance that matters for the task. Omit the robot and gripper.
Use the task as a hint. Mark the manipulated object only when it is visible and identifiable.
Return a JSON object with keys objects (a list of names), surface_description (a short string),
and interaction_object (one of the names or null). The task is given below.
"""


def normalize(row, task, indices):
    names = row.get("objects")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) and n.strip() for n in names):
        raise ValueError("Expected a nonempty list of object names")
    target = row.get("interaction_object")
    if target is not None and target not in names:
        raise ValueError("The interaction object must appear in the inventory")
    surface = row.get("surface_description")
    if not isinstance(surface, str) or not surface.strip():
        raise ValueError("Missing support surface description")
    return dict(objects=list(dict.fromkeys(names)), surface_description=surface,
                interaction_object=target, interaction_object_matched=target is not None,
                task_instruction=task, frame_indices=indices, prompt_version="inventory-v1")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("bridge", "fractal"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--episodes", type=episodes, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--online", action="store_true", help="Send the sampled frames and instruction to OBJECT_MODEL")
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.online:
        from annotator.utils.llm_client import LLMClient, image_to_data_url
        client = LLMClient()
    key = "image_0" if args.dataset == "bridge" else "image"
    loader = LeRobotLoader(str(args.root), image_key="observation.images." + key, prefer_direct=True)
    loader.load()
    result = {}
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        root = Path(tmp)
        for idx in args.episodes:
            task, _ = loader.get_episode_instruction(idx)
            length = loader.get_episode_metadata(idx)["length"]
            indices = sorted({round((length - 1) * i / 4) for i in range(5)})
            frames = [f["image"] for f in loader.iter_episode(idx) if f["frame_index"] in indices]
            if not frames or len(indices) != len(frames):
                raise ValueError(f"Missing frames in episode {idx}")
            name = f"episode_{idx:06d}"
            if args.online:
                row = client.chat_with_images_json([image_to_data_url(im) for im in frames],
                                                   PROMPT + task, image_detail="high")
                result[name] = normalize(row, task, indices)
            else:
                folder = root / name
                folder.mkdir()
                (folder / "prompt.txt").write_text(PROMPT + task)
                for i, im in zip(indices, frames):
                    im.save(folder / f"frame_{i:06d}.png")
                result[name] = dict(objects=[], surface_description="", interaction_object=None,
                                    task_instruction=task, frame_indices=indices)
        (root / "object_list.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        root.rename(args.output)
    print(args.output / "object_list.json")


if __name__ == "__main__":
    main()
