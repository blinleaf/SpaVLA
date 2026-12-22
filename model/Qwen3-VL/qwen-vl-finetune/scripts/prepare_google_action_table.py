"""Build a Google Robot action decoder indexed by BF16 predictions.

Each row stores six FP32 pose components and gripper openness. The pose
mapping uses the training and controller quantiles. The gripper uses
the controller bounds directly.
"""

import argparse
import json
from pathlib import Path

import numpy as np


FT = Path(__file__).resolve().parents[1]
STATS = FT.parents[1] / "stats"


def load_quantiles(path):
    stats = json.loads(path.read_text(encoding="utf-8"))["statistics"]["action"]
    bounds = np.asarray([stats["q01"], stats["q99"]], dtype=np.float64)
    if bounds.shape != (2, 7) or not np.isfinite(bounds).all() or not (bounds[0] < bounds[1]).all():
        raise ValueError(f"Expected seven finite action ranges in {path}")
    return bounds


def build_table(training, inference):
    """Return the Google Robot BF16-to-FP32 map, including gripper openness."""
    units = (inference[1, :6] - inference[0, :6]) / (training[1, :6] - training[0, :6])
    units = units.astype(np.float32).astype(np.float64)
    if not np.allclose(inference[:, :6], training[:, :6] * units, rtol=1e-12, atol=0):
        raise ValueError("Incompatible Google training and inference pose bounds")
    if not (np.array_equal(training[:, 6], [0, 1]) and np.array_equal(inference[:, 6], [-1.5, 1])):
        raise ValueError("Expected the Google gripper bounds")

    # The upper 16 bits of an IEEE FP32 value encode a BF16 value exactly.
    codes = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
    codes[~np.isfinite(codes)] = 0  # the inference server rejects those inputs
    fraction = (codes.astype(np.float64)[:, None] + 1.0) / 2.0
    pose = training[0, :6] + fraction * (training[1, :6] - training[0, :6])
    # Round the pose to FP32 before converting to the controller range.
    values = np.empty((65536, 7), dtype=np.float32)
    values[:, :6] = pose.astype(np.float32).astype(np.float64) * units
    gripper = inference[0, 6] + fraction[:, 0] * (inference[1, 6] - inference[0, 6])
    limit = np.finfo(np.float32).max
    values[:, 6] = np.clip(gripper, -limit, limit)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=FT / "configs/manispatial/fractal_training_stats.json")
    parser.add_argument("--stats", type=Path, default=STATS / "google_robot_stats.json")
    parser.add_argument("--output", type=Path, default=STATS / "google_robot_bf16.npz")
    args = parser.parse_args()
    bounds = load_quantiles(args.stats)
    values = build_table(load_quantiles(args.training), bounds)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, format_version=1, bounds=bounds, values=values)
    print(f"Wrote the Google Spatial action table to {args.output}")


if __name__ == "__main__":
    main()
