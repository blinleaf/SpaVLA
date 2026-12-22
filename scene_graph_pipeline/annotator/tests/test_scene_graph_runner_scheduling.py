import json
import tempfile
import threading
import unittest
from pathlib import Path

from annotator.pipeline.scene_graph.temporal_object_graph import (
    metric_scene_graph_rejection,
)
from annotator.scripts.run_scene_graph_v3_bridge_eval import (
    _GpuPhaseLease,
    _has_independent_depth_lane,
    _resolve_gpu_lane_map,
    _validate_segmentation_lane_affinity,
    _v3_outcome,
)
from annotator.scripts.run_scene_graph_visualization_3gpu import (
    _episode_outcome,
    _production_eligibility,
)


class GpuPhaseLeaseTest(unittest.TestCase):
    def test_release_is_idempotent_and_returns_slot(self):
        semaphore = threading.BoundedSemaphore(1)
        self.assertTrue(semaphore.acquire(blocking=False))
        lease = _GpuPhaseLease(semaphore)

        self.assertTrue(lease.release())
        self.assertFalse(lease.release())
        self.assertGreaterEqual(lease.hold_seconds, 0.0)

        self.assertTrue(semaphore.acquire(blocking=False))
        semaphore.release()

    def test_metric_rejection_is_resumable_but_not_successful(self):
        graph = metric_scene_graph_rejection(
            n_frames=3,
            reasons=["calibration_unavailable"],
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = root / "episode_000000_annotation.json"
            annotation.write_text(json.dumps({
                "n_frames": 3,
                "scene_graph_v3": graph,
            }))
            self.assertEqual(_v3_outcome(annotation), "rejected")

            episode_dir = root / "ep000"
            episode_dir.mkdir()
            (episode_dir / "scene_graph_v3.json").write_text(
                json.dumps(graph)
            )
            for filename in (
                "hybrid_scene_graph_mask.mp4",
                "scene_graph.mp4",
            ):
                (episode_dir / filename).write_bytes(b"video")
            self.assertEqual(_episode_outcome(root, 0), "rejected")

    def test_input_contract_rejections_are_not_in_success_denominator(self):
        for reason, expected_code in (
            ("missing_task_instruction", "missing_task_instruction"),
            ("missing_interaction_target", "missing_interaction_target"),
            ("no_action_instruction", "no_action"),
        ):
            graph = metric_scene_graph_rejection(
                n_frames=3,
                reasons=[reason],
            )
            self.assertEqual(
                _production_eligibility(graph),
                (False, expected_code),
            )

        technical_failure = metric_scene_graph_rejection(
            n_frames=3,
            reasons=["calibration_unavailable"],
        )
        self.assertEqual(
            _production_eligibility(technical_failure),
            (True, None),
        )
        self.assertEqual(
            _production_eligibility({"success": True}),
            (True, None),
        )


class GpuLaneMapTest(unittest.TestCase):
    def test_depth_overlap_requires_a_distinct_physical_lane(self):
        self.assertTrue(_has_independent_depth_lane({
            "depth": 0, "segmentation": 1, "cotracker": 2,
        }))
        self.assertFalse(_has_independent_depth_lane({
            "depth": 0, "segmentation": 1, "cotracker": 0,
        }))
        self.assertFalse(_has_independent_depth_lane({
            "depth": 0, "segmentation": 0, "cotracker": 0,
        }))

    def test_auto_topology_serializes_every_service_on_one_card(self):
        self.assertEqual(
            _resolve_gpu_lane_map("auto", visible_gpu_count=1),
            {"depth": 0, "segmentation": 0, "cotracker": 0},
        )

    def test_auto_topology_isolates_segmentation_on_two_cards(self):
        self.assertEqual(
            _resolve_gpu_lane_map("auto", visible_gpu_count=2),
            {"depth": 0, "segmentation": 1, "cotracker": 0},
        )

    def test_explicit_named_topology_is_validated(self):
        self.assertEqual(
            _resolve_gpu_lane_map(
                "depth=1,segmentation=0,cotracker=1",
                visible_gpu_count=2,
            ),
            {"depth": 1, "segmentation": 0, "cotracker": 1},
        )
        with self.assertRaisesRegex(ValueError, "exceeds 1 visible"):
            _resolve_gpu_lane_map(
                "depth=0,segmentation=1,cotracker=0",
                visible_gpu_count=1,
            )

    def test_sam31_physical_gpu_must_match_scheduler_lane(self):
        health = {
            "segmentation": {"primary": {"physical_gpu_index": 1}},
        }
        _validate_segmentation_lane_affinity(
            health,
            {"depth": 0, "segmentation": 1, "cotracker": 2},
        )
        with self.assertRaisesRegex(RuntimeError, "reports physical GPU 1"):
            _validate_segmentation_lane_affinity(
                health,
                {"depth": 0, "segmentation": 2, "cotracker": 1},
            )
        # Old/external services without physical provenance remain compatible.
        _validate_segmentation_lane_affinity(
            {"segmentation": {"primary": {}}},
            {"depth": 0, "segmentation": 2, "cotracker": 1},
        )


if __name__ == "__main__":
    unittest.main()
