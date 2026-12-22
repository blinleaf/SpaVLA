"""Tests for Scene Graph V3 aggregate evaluation."""

import json
import tempfile
import unittest
from pathlib import Path

from annotator.scripts.evaluate_scene_graph_v3 import (
    MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M as EVALUATOR_UNCERTAINTY_LIMIT_M,
    aggregate,
    audit_manifest,
    find_graphs,
    summarize_graph,
)
from annotator.pipeline.scene_graph.temporal_object_graph import (
    MAX_MANIPULATED_PREDICTION_UNCERTAINTY_M as VALIDATOR_UNCERTAINTY_LIMIT_M,
)


class SceneGraphV3EvaluationTest(unittest.TestCase):
    def test_evaluator_uncertainty_limit_matches_production_validator(self):
        self.assertEqual(
            EVALUATOR_UNCERTAINTY_LIMIT_M,
            VALIDATOR_UNCERTAINTY_LIMIT_M,
        )

    def test_annotation_filename_wins_over_range_directory(self):
        row = summarize_graph(
            Path(
                "/tmp/bridge_ep004_007/episode_000007_annotation.json"
            ),
            {"success": False, "instances": []},
        )
        self.assertEqual(row["episode"], 7)

    def test_finder_combines_artifact_and_annotation_directories(self):
        graph = {
            "schema_version": 3,
            "graph_type": "instance_spatiotemporal",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact_dir = root / "ep000"
            annotation_dir = root / "production"
            artifact_dir.mkdir()
            annotation_dir.mkdir()
            (artifact_dir / "scene_graph_v3.json").write_text(
                json.dumps(graph)
            )
            (artifact_dir / "episode_000000_annotation.json").write_text(
                json.dumps({"scene_graph_v3": graph})
            )
            (annotation_dir / "episode_000001_annotation.json").write_text(
                json.dumps({"scene_graph_v3": graph})
            )
            found = list(find_graphs(root))
        self.assertEqual(len(found), 2)

    def test_summary_and_risk_stratification(self):
        trusted_graph = {
            "schema_version": 3,
            "success": True,
            "graph_mode": "metric_3d",
            "calibration": {"success": True, "status": "ok"},
            "n_frames": 10,
            "quality": {"trusted": True},
            "instances": [{
                "instance_id": "cup_01",
                "geometry_status": "valid",
                "identity_confidence": 0.9,
                "semantic_confidence": 0.9,
                "observation_ratio": 1.0,
                "center_std_m": [0.01, 0.01, 0.0],
            }],
            "static_edges": [{
                "valid": True,
                "trusted": True,
                "abstained_axes": ["z"],
            }],
            "dynamic_edges": [],
            "identity_conflicts": [],
            "metadata": {},
            "snapshots": {},
        }
        risky_graph = {
            **trusted_graph,
            "quality": {"trusted": False},
            "instances": [{
                **trusted_graph["instances"][0],
                "identity_confidence": 0.2,
                "semantic_confidence": 0.1,
                "geometry_status": "identity_conflict",
                "identity_flags": ["single_reference_identity"],
            }],
            "identity_conflicts": [{
                "labels": ["cup_01", "cup_02"],
                "resolution": {"status": "unresolved"},
            }],
            "metadata": {
                "semantic_multiplicity_unverified": ["cup"],
            },
        }
        rows = [
            summarize_graph(Path("/tmp/ep001/scene_graph_v3.json"), trusted_graph),
            summarize_graph(Path("/tmp/ep002/scene_graph_v3.json"), risky_graph),
        ]
        summary = aggregate(rows)
        self.assertEqual(summary["episodes_found"], 2)
        self.assertEqual(summary["episodes_successful"], 2)
        self.assertEqual(summary["episodes_rejected"], 0)
        self.assertEqual(summary["calibrations_successful"], 2)
        self.assertEqual(summary["episodes_trusted"], 1)
        self.assertEqual(summary["identity_conflicts"], 1)
        self.assertEqual(summary["unresolved_identity_conflicts"], 1)
        self.assertEqual(summary["low_semantic_instances"], 1)
        self.assertEqual(summary["single_reference_instances"], 1)
        self.assertEqual(summary["unverified_same_label_groups"], 1)
        audit = audit_manifest(rows, 1)
        self.assertEqual(audit[0]["episode"], 2)

    def test_metric_complete_audit_enforces_prediction_uncertainty(self):
        graph = {
            "schema_version": 3,
            "success": True,
            "graph_mode": "metric_3d",
            "calibration": {
                "success": True,
                "publishable": True,
                "status": "ok",
                "quality_report": {
                    "metric_scale_status": "applied",
                    "metric_scale_cross_validated_weak": True,
                    "metric_validation_3d_p95_m": 0.02,
                    "depth_temporal_stabilization": {"status": "applied"},
                },
            },
            "annotation_policy": {
                "version": "metric_complete_v4_target_verified",
            },
            "manipulated_object_validation": {
                "status": "verified",
            },
            "n_frames": 1,
            "quality": {"trusted": False},
            "manipulated_objects": ["cloth_01"],
            "instances": [{
                "instance_id": "cloth_01",
                "geometry_status": "valid",
                "identity_confidence": 0.8,
                "semantic_confidence": 0.9,
                "frame_geometry": [{
                    "valid": True,
                    "center_base": [0.0, 0.0, 0.1],
                    "source": "eef_centroid_prediction",
                    "uncertainty_p95_m": 0.033,
                }],
            }],
            "static_edges": [],
            "dynamic_edges": [],
            "identity_conflicts": [],
            "metadata": {},
            "snapshots": {},
        }

        row = summarize_graph(
            Path("/tmp/ep003/scene_graph_v3.json"), graph,
        )

        self.assertFalse(row["metric_complete"])
        self.assertEqual(row["prediction_uncertainty_violations"], 1)
        self.assertEqual(row["metric_scale_status"], "applied")
        self.assertEqual(
            row["depth_temporal_stabilization_status"], "applied",
        )


if __name__ == "__main__":
    unittest.main()
