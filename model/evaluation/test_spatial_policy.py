"""Exercise the public evaluation client without a policy checkpoint or simulator."""

from pathlib import Path
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np

MODEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODEL / "Qwen3-VL/qwen-vl-finetune"))
from spavla_policy import SpatialPolicy


class TestSpatialPolicy(unittest.TestCase):
    def setUp(self):
        prediction = json.loads((MODEL / "examples/demo.json").read_text())
        self.chunk = np.asarray(prediction["actions"])
        self.image = np.zeros((16, 16, 3), dtype=np.uint8)
        with patch("spavla_policy.socket.create_connection"), patch.object(
            SpatialPolicy, "_request", return_value=prediction["server"]
        ):
            self.policy = SpatialPolicy()

    def test_replan_and_reset(self):
        requests = []

        def request(kind, **fields):
            requests.append((kind, fields))
            if kind == "reset":
                return fields
            return {"actions": self.chunk.tolist()}

        self.policy._request = request
        self.policy.reset_with_seed("pick", 7)
        steps = [self.policy.step(self.image, "pick") for _ in range(5)]
        np.testing.assert_array_equal(steps[:4], self.chunk)
        np.testing.assert_array_equal(steps[4], self.chunk[0])
        self.assertEqual([r[0] for r in requests], ["reset", "predict", "predict"])
        np.testing.assert_array_equal(requests[-1][1]["robot_state"], np.zeros(8))
        # A second episode can have the same instruction. It must discard queued actions.
        self.policy.reset_with_seed("pick", 8)
        np.testing.assert_array_equal(self.policy.step(self.image, "pick"), self.chunk[0])
        self.assertEqual(requests[-2], ("reset", {"inference_seed": 8}))
        np.testing.assert_array_equal(self.policy.step(self.image, "place"), self.chunk[0])
        self.assertEqual(requests[-2][0], "reset")
        self.assertEqual(requests[-1][1]["instruction"], "place")

    def test_invalid_responses(self):
        with patch.object(self.policy, "_request", return_value={"inference_seed": 42}):
            with self.assertRaises(RuntimeError):
                self.policy.reset_with_seed("pick", 43)
        self.policy.instruction = "pick"
        for actions in (self.chunk[:3], np.full((4, 7), np.nan)):
            with self.subTest(shape=actions.shape), patch.object(
                self.policy, "_request", return_value={"actions": actions}
            ):
                with self.assertRaises(ValueError):
                    self.policy.step(self.image, "pick")


if __name__ == "__main__":
    unittest.main()
