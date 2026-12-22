"""Extract the Bridge scene-graph example from the ManiSpatial v3.0 split."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import av
import pyarrow as pa
import pyarrow.parquet as pq


def extract(source: Path, output: Path) -> None:
    video_key = "observation.images.image_0"
    length = 45
    info = json.loads((source / "meta/info.json").read_text())
    meta = source / "meta/episodes/chunk-000/file-000.parquet"
    ep = next(pq.ParquetFile(meta).iter_batches(batch_size=1)).to_pylist()[0]
    expected = {
        "episode_index": 0, "source_episode_index": 1, "length": length,
        "dataset_from_index": 0, "data/chunk_index": 0, "data/file_index": 0,
        f"videos/{video_key}/chunk_index": 0, f"videos/{video_key}/file_index": 0,
        f"videos/{video_key}/from_timestamp": 0,
    }
    sample = json.loads(Path(__file__).with_name("bridge.json").read_text())["episode_000001"]
    if (any(ep.get(k) != v for k, v in expected.items())
            or ep["tasks"] != [sample["task_instruction"]] or info["fps"] != 5):
        raise ValueError("Expected the first demonstration of ManiSpatial-565K-bridge v3.0")

    frames = next(pq.ParquetFile(source / "data/chunk-000/file-000.parquet").iter_batches(batch_size=length))
    if (frames["source_episode_index"].to_pylist() != [1] * length
            or frames["frame_index"].to_pylist() != list(range(length))):
        raise ValueError("Unexpected Bridge frame sequence")
    table = pa.Table.from_batches([frames]).drop(["source_episode_index"])
    table = table.set_column(table.schema.get_field_index("episode_index"), "episode_index",
                             pa.array([1] * length, type=frames["episode_index"].type))
    data = output / "data/chunk-000/episode_000001.parquet"
    data.parent.mkdir(parents=True)
    pq.write_table(table, data)

    # The example starts on a keyframe. Copy the packets without re-encoding.
    video = output / "videos/chunk-000" / video_key / "episode_000001.mp4"
    video.parent.mkdir(parents=True)
    src = source / "videos" / video_key / "chunk-000/file-000.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:v:0",
                    "-frames:v", str(length), "-c:v", "copy", str(video)], check=True)
    with av.open(str(video)) as container:
        if sum(1 for frame in container.decode(video=0)) != length:
            raise ValueError("Incomplete Bridge video")

    features = dict(info["features"])
    features.pop("source_episode_index", None)
    meta = output / "meta"
    meta.mkdir()
    records = {
        "info.json": {
            "codebase_version": "v2.0", "robot_type": info["robot_type"], "fps": info["fps"],
            "total_episodes": 1, "total_frames": length, "total_tasks": 1,
            "total_videos": 1, "total_chunks": 1, "chunks_size": 1000, "features": features,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        },
        "episodes.jsonl": {"episode_index": 1, "tasks": ep["tasks"], "length": length},
        "tasks.jsonl": {"task_index": int(frames["task_index"][0].as_py()), "task": ep["tasks"][0]},
    }
    for name, record in records.items():
        (meta / name).write_text(json.dumps(record) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="ManiSpatial-565K-bridge v3.0 directory")
    parser.add_argument("output", type=Path, help="New directory for the example recording")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / "bridge"
        extract(args.source, staged)
        staged.rename(args.output)
    print(f"Bridge episode 1: {args.output}")
