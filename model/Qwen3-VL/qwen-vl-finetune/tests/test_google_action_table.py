"""Check the Google Robot action decoder for every finite BF16 input."""

import hashlib
import unittest
from pathlib import Path

import numpy as np

from qwenvl.eval.spavla_server import load_action_stats, unnormalize_actions
from scripts.prepare_google_action_table import build_table, load_quantiles


FT = Path(__file__).resolve().parents[1]
TABLE = FT.parents[1] / "stats/google_robot_bf16.npz"
BOUNDS = TABLE.with_name("google_robot_stats.json")
TRAINING = FT / "configs/manispatial/fractal_training_stats.json"


class GoogleActionTableTest(unittest.TestCase):
    def test_controller_equivalence(self):
        values = (np.arange(65536, dtype=np.uint32) << 16).view(np.float32)
        chunk = np.repeat(values[np.isfinite(values), None], 7, axis=1)
        stats = load_action_stats(TABLE, "q99")
        expected_bounds = load_quantiles(BOUNDS)
        np.testing.assert_array_equal(np.stack(stats[:2]), expected_bounds)
        rebuilt = build_table(load_quantiles(TRAINING), expected_bounds)
        np.testing.assert_array_equal(stats[2], rebuilt)
        decoded = unnormalize_actions(chunk, *stats)
        self.assertEqual(decoded.shape, (65280, 7))
        self.assertEqual(decoded.dtype, np.float32)
        self.assertTrue(np.isfinite(decoded).all())
        # Reference digest in ascending BF16 bit order, including gripper openness.
        self.assertEqual(
            hashlib.sha256(decoded.astype("<f4").tobytes()).hexdigest(),
            "589f62674268e29bd1e5a6aec2f62de7e6aac6fd55fdbec246b70330b6e7cafe",
        )

    def test_reject_incompatible_inputs(self):
        stats = load_action_stats(TABLE, "q99")
        with self.assertRaises(ValueError):
            load_action_stats(TABLE, "min_max")
        for value in (np.nan, np.inf, 0.1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                unnormalize_actions(np.full((1, 7), value, dtype=np.float32), *stats)


if __name__ == "__main__":
    unittest.main()
