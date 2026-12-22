"""Bridge-only metric admission; unchanged numeric facts and Fractal policy."""
from concurrent.futures import ThreadPoolExecutor
import copy

import numpy as np
import pytest

from src.episode import Episode
from src.v4_rules import (
    _snapshot_endpoint_point,
    _target_gate_failures,
    build_rule_plan,
    intervals_overlap,
    metric_fact,
    point_at,
)
from src.v4_sources import EpisodeRef


class Masks:
    labels = ["pot_01"]

    def __init__(self, present=True):
        self.present = present

    def mask(self, instance_id, frame_idx):
        return np.ones((4, 4), dtype=bool) if self.present else None


def episode(dataset="bridge", *, visibility=.4, confidence=.5, overlap=.5):
    return Episode(idx=7, raw={
        "dataset": dataset, "success": True, "n_frames": 2,
        "instruction": "move the pot to the sink",
        "scene_graph_v3": {
            "success": True,
            "annotation_policy": {"retained_instance_ids": ["pot_01"]},
            "manipulated_object_validation": {
                "status": "verified", "action_class": "free_rigid",
                "selected_instance_id": "pot_01",
            },
            "instances": [{
                "instance_id": "pot_01", "label": "pot",
                "role": "manipulated_object", "relation_eligible": True,
                "center_base": [.25, .02, .04],
                "geometry_uncertainty_p95_m": .01, "confidence": .9,
                "temporal_states": [{
                    "frame_idx": 0, "published_visible_mask": True,
                    "visible_fraction": visibility, "confidence": confidence,
                    "robot_occlusion_overlap": overlap,
                }],
            }],
            "snapshots": {
                "initial": {"frame_idx": 0},
                "final": {"frame_idx": 1, "geometry": {
                    "center_base": [.45, .02, .04], "confidence": .5,
                }},
            },
        },
    })


def test_bridge_gate_admits_moderate_occlusion_without_changing_geometry():
    ep = episode()
    point = point_at(ep, Masks(), "pot_01", 0)
    assert point is not None
    assert point["center_base_m"] == [.25, .02, .04]
    assert point["uncertainty_p95_m"] == .01
    assert point["geometry_confidence"] == .9
    assert point["visibility"]["confidence"] == .5
    assert not _target_gate_failures(ep, Masks(), "pot_01", 0)


@pytest.mark.parametrize("kwargs,reason", [
    ({"visibility": .3999}, "visible_fraction_below_metric_threshold"),
    ({"confidence": .4999}, "object_confidence_below_metric_threshold"),
    ({"overlap": .5001}, "robot_occlusion_above_metric_threshold"),
    ({"confidence": None}, "object_confidence_below_metric_threshold"),
    ({"visibility": float("nan")}, "visible_fraction_below_metric_threshold"),
])
def test_bridge_still_reports_each_remaining_gate(kwargs, reason):
    ep = episode(**kwargs)
    assert point_at(ep, Masks(), "pot_01", 0) is None
    assert _target_gate_failures(ep, Masks(), "pot_01", 0) == [reason]


@pytest.mark.parametrize("change", [
    {"center_base": None}, {"center_base": [float("nan"), 0., 0.]},
    {"geometry_uncertainty_p95_m": None}, {"geometry_uncertainty_p95_m": -.01},
    {"relation_eligible": False},
])
def test_relaxation_never_admits_missing_or_invalid_metric_geometry(change):
    ep = episode()
    ep.instances["pot_01"].update(change)
    assert point_at(ep, Masks(), "pot_01", 0) is None


def test_missing_or_unpublished_masks_are_not_silently_replaced_by_pixels():
    ep = episode()
    assert point_at(ep, Masks(present=False), "pot_01", 0) is None
    ep.instances["pot_01"]["temporal_states"][0]["published_visible_mask"] = False
    assert point_at(ep, Masks(), "pot_01", 0) is None


def test_fractal_thresholds_remain_strict_even_in_mixed_dataset_workers():
    datasets = ["bridge", "fractal"] * 30
    with ThreadPoolExecutor(max_workers=8) as pool:
        actual = list(pool.map(
            lambda ds: point_at(episode(ds), Masks(), "pot_01", 0) is not None,
            datasets,
        ))
    assert actual == [ds == "bridge" for ds in datasets]
    ep = episode("fractal", visibility=.7, confidence=.7, overlap=.25)
    assert point_at(ep, Masks(), "pot_01", 0) is not None
    assert not _target_gate_failures(ep, Masks(), "pot_01", 0)


@pytest.mark.parametrize("dataset,confidence,usable", [
    ("bridge", .5, True), ("bridge", .4999, False),
    ("fractal", .5, False), ("fractal", .7, True),
])
def test_snapshot_floor_is_dataset_scoped_and_preserves_uncertainty(dataset, confidence, usable):
    ep = episode(dataset)
    ep.snapshot("final")["geometry"]["confidence"] = confidence
    target = {"instance_id": "pot_01", "label": "pot"}
    endpoint = _snapshot_endpoint_point(ep, target)
    assert (endpoint is not None) is usable
    if endpoint:
        assert endpoint[0] == 1
        assert endpoint[1]["center_base_m"] == [.45, .02, .04]
        assert endpoint[1]["uncertainty_p95_m"] == .01
        assert endpoint[1]["geometry_confidence"] == confidence


def test_relaxation_does_not_shrink_uncertainty_or_allow_overlapping_intervals():
    point = point_at(episode(), Masks(), "pot_01", 0)
    a = metric_fact(.10, point, point, metric_verified=False)
    b = metric_fact(.11, point, point, metric_verified=False)
    assert a["interval_m"] == [.08, .12]
    assert a["value_cm"] == 10 and a["wording"] == "about"
    assert intervals_overlap(a, b)


def test_plan_logs_bridge_policy_and_resolves_missing_dataset_from_explicit_route():
    ep = episode()
    del ep.raw["dataset"]
    original = copy.deepcopy(ep.raw)
    plan = build_rule_plan(EpisodeRef("bridge", 7), ep, Masks())
    assert ep.raw == original
    assert plan.context["metric_geometry_usable"] is True
    assert plan.context["visibility_gate"] == {
        "mode": "metric_candidate_only", "never_blocks_model_call": True,
        "published_mask_required": True, "visible_fraction_min": .4,
        "object_confidence_min": .5, "robot_occlusion_overlap_max": .5,
    }
    assert plan.context["geometry_gate"]["snapshot_confidence_min"] == .5
    assert not plan.context["operated_target_pre_action_audit"]["failures"]


def test_plan_refuses_dataset_misrouting_instead_of_applying_bridge_policy_to_fractal():
    with pytest.raises(ValueError, match="annotation dataset"):
        build_rule_plan(EpisodeRef("bridge", 7), episode("fractal"), Masks())
