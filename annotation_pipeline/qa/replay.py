"""Regenerate one episode from local graph, video, and an archived V4 call."""
import argparse
import hashlib
import json
from pathlib import Path

from src.config import Layout
from src.v4_config import load_input_config
from src.v4_prompt import render_system
from src.v4_run import _annotate_one, _episode_paths
from src.v4_sources import EpisodeRef, preflight


class Replay:
    provider = "offline"
    model = "archived-response"
    reasoning_effort = None

    def __init__(self, payload, request_path):
        self.call = json.loads(payload)
        self.digest = hashlib.sha256(payload).hexdigest()
        self.request = request_path

    def complete_json_with_meta(self, **kwargs):
        current = json.loads(self.request.read_text())
        for key in ("dataset", "episode_idx", "candidate_slot_ids"):
            if self.call[key] != current[key]:
                raise ValueError(f"Archived input differs in {key}")
        differences = [key for key in ("profile", "system", "user", "prompt_sha256", "image_detail", "content_order")
                       if self.call.get(key) != current.get(key)]
        if differences:
            print("Archived prompt differs in", ", ".join(differences), flush=True)
        return self.call["reply"], dict(archive_sha256=self.digest, changed_fields=differences, usage={})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--call", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    payload = args.call.read_bytes()
    source = json.loads(payload)
    ref = EpisodeRef(source["dataset"], source["episode_idx"])
    inputs = load_input_config(args.config)
    errors = preflight([ref], inputs=inputs)
    if errors:
        p.error("\n".join(errors))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    layout = Layout(run_tag=root.name, root=root).ensure()
    client = Replay(payload, _episode_paths(layout, ref)["request"])
    record = _annotate_one(ref, layout, client=client, system=render_system(ref.dataset),
                           max_completion_tokens=None, inputs=inputs)
    if not record["success"]:
        raise SystemExit(f"{ref.key}  {record.get('error') or record['status']}")


if __name__ == "__main__":
    main()
