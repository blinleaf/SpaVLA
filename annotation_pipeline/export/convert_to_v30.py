#!/usr/bin/env python
"""Convert an exported v2.1 root to LeRobot v3.0 with the official lerobot converter functions.

Same steps as `lerobot/scripts/convert_dataset_v21_to_v30.py::convert_dataset`, but writes to a
separate output root and never moves, deletes or pushes the input. Videos are concatenated by
stream copy (no re-encode). The ManiSpatial `annotations/` folder is copied unchanged.

Must run with lerobot >= 0.4 (codebase v3.0):
  <venv_lr07>/bin/python convert_to_v30.py --src <v2.1 root> --dst <v3.0 root>
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def tree_digest(root):
    """sha256 over (relative path, file sha256) of every file, to prove the input is untouched."""
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        if p.is_file():
            h.update(f"{p.relative_to(root)}\0{sha256_file(p)}\n".encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    if dst.exists():
        sys.exit(f"refusing to overwrite {dst}")

    from lerobot.datasets import CODEBASE_VERSION
    from lerobot.datasets.utils import DEFAULT_DATA_FILE_SIZE_IN_MB, DEFAULT_VIDEO_FILE_SIZE_IN_MB
    from lerobot.scripts import convert_dataset_v21_to_v30 as conv
    assert CODEBASE_VERSION == "v3.0", CODEBASE_VERSION

    conv.validate_local_dataset_version(src)
    before = tree_digest(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    conv.convert_info(src, dst, DEFAULT_DATA_FILE_SIZE_IN_MB, DEFAULT_VIDEO_FILE_SIZE_IN_MB)
    conv.convert_tasks(src, dst)
    episodes_metadata = conv.convert_data(src, dst, DEFAULT_DATA_FILE_SIZE_IN_MB)
    episodes_videos_metadata = conv.convert_videos(src, dst, DEFAULT_VIDEO_FILE_SIZE_IN_MB)
    conv.convert_episodes_metadata(src, dst, episodes_metadata, episodes_videos_metadata)
    shutil.copytree(src / "annotations", dst / "annotations")
    after = tree_digest(src)
    assert before == after, "input root changed during conversion"
    print(json.dumps({"src": str(src), "dst": str(dst), "src_tree_sha256": after,
                      "data_file_size_in_mb": DEFAULT_DATA_FILE_SIZE_IN_MB,
                      "video_file_size_in_mb": DEFAULT_VIDEO_FILE_SIZE_IN_MB}))


if __name__ == "__main__":
    main()
