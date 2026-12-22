from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from src.episode import Episode
from src.v4_droid_metrics import normalized_episode, point_at, geometry_at
from src.v4_rules import _destination_action_allowed, build_rule_plan
from src.v4_sources import EpisodeRef


def fixture():
    instances = [
        {"instance_id": "cloth", "label": "blue cloth", "role": "manipulated_object",
         "relation_eligible": True, "shape_mode": "deformable", "geometry_status": "valid",
         "geometry_uncertainty_p95_m": .02,
         "temporal_states": [{"frame_idx": f, "published_visible_mask": True, "confidence": .2,
                              "visible_fraction": .4, "robot_occlusion_overlap": .3} for f in [0,2]],
         "frame_geometry": [{"frame_idx": f, "valid": True, "center_base": [.5,.1*f,0],
                             "confidence": .2, "uncertainty_p95_m": .02,
                             "source": "droid_gt_depth_fused_fixed_views"} for f in [0,2]]},
        {"instance_id": "cup__ext2_cam", "label": "red cup", "role": "static_object",
         "relation_eligible": True, "shape_mode": "static", "geometry_status": "valid",
         "geometry_source": "droid_gt_depth_single_fixed_view", "center_base": [.6,-.3,0],
         "geometry_uncertainty_p95_m": .025, "confidence": .25,
         "identity_flags": ["secondary_fixed_view_only"], "reference_frame_indices": [0,2],
         "temporal_states": []},
    ]
    ep = Episode(7, {"dataset": "droid", "episode_idx": 7, "n_frames": 3,
        "success": True, "instruction": "Move the cloth to the left",
        "scene_graph_v3": {"instances": instances, "success": True,
            "annotation_policy": {"retained_instance_ids": [i['instance_id'] for i in instances]},
            "manipulated_object_validation": {"status": "verified", "selected_instance_ids": ["cloth"], "action_class": "deformable"},
            "calibration": {"success": True, "trusted": True, "publishable": True, "status": "ok"}}})
    class Masks:
        primary_camera = "ext1_cam"
        labels = ["cloth", "cup"]
        frame_shape = (10,10)
        def view(self, camera):
            return SimpleNamespace(mask=lambda iid,f: np.ones((10,10),bool)
                                   if (camera,iid) in {('ext1_cam','cloth'),('ext2_cam','cup')} else None)
        def mask(self,iid,frame):return self.view(self.primary_camera).mask(iid,frame)
    return ep, Masks()


def test_confidence_is_preserved_not_promoted():
    ep, masks = fixture()
    p = point_at(ep,masks,'cloth',0)
    assert p['geometry_confidence'] == .2
    assert p['visibility']['confidence'] == .2
    assert p['visibility']['visible_fraction'] == .4


def test_secondary_namespace_is_bound_only_to_its_published_view_and_frame():
    ep, masks = fixture()
    p=point_at(ep,masks,'cup__ext2_cam',0)
    assert p['visibility']['camera']=='ext2_cam'
    assert p['visibility']['mask_instance_id']=='cup'
    assert p['visibility']['confidence'] is None
    assert point_at(ep,masks,'cup__ext2_cam',1) is None
    ep.instances['cup__ext2_cam']['identity_flags']=[]
    assert point_at(ep,masks,'cup__ext2_cam',0) is None


def test_secondary_alias_cannot_steal_an_existing_canonical_identity():
    ep,masks=fixture()
    ep.graph['instances'].append({'instance_id':'cup'})
    assert point_at(ep,masks,'cup__ext2_cam',0) is None


def test_canonical_other_fixed_view_observation_survives_primary_occlusion():
    ep,masks=fixture()
    ep.instances['cloth']['temporal_states'][0]['published_visible_mask']=False
    masks.view=lambda camera:SimpleNamespace(mask=lambda iid,f:np.ones((10,10),bool)
                                            if camera=='ext2_cam' and iid=='cloth' else None)
    point=point_at(ep,masks,'cloth',0)
    assert point['visibility']['camera']=='ext2_cam'
    assert point['visibility']['identity_binding']=='canonical_id_other_fixed_view'


@pytest.mark.parametrize('mutation',['prediction','invalid','missing_frame','nan','no_uncertainty','untrusted','missing_mask'])
def test_bad_geometry_is_not_admitted(mutation):
    ep,masks=fixture(); obj=ep.instances['cloth'];row=obj['frame_geometry'][0]
    if mutation=='prediction':row['source']='temporal_cv_endpoint_hold'
    elif mutation=='invalid':row['valid']=False
    elif mutation=='missing_frame':row['frame_idx']=1;obj['center_base']=[1,2,3]
    elif mutation=='nan':row['center_base'][0]=float('nan')
    elif mutation=='no_uncertainty':row.pop('uncertainty_p95_m')
    elif mutation=='untrusted':ep.graph['calibration']['trusted']=False
    elif mutation=='missing_mask':masks.view=lambda camera:SimpleNamespace(mask=lambda *args:None)
    assert point_at(ep,masks,'cloth',0) is None


def test_calibration_is_normalized_without_mutating_source():
    ep,_=fixture();raw=deepcopy(ep.raw)
    adjusted=normalized_episode(ep)
    assert adjusted.raw['metric_calibration']['metric_verified'] is True
    assert ep.raw==raw and 'metric_calibration' not in ep.raw


def test_cloth_translation_is_not_confused_with_folding_and_other_routes_unchanged():
    ep,_=fixture()
    assert _destination_action_allowed(ep)
    assert not _destination_action_allowed(Episode(ep.idx,{**ep.raw,'instruction':'Fold the cloth'}))
    assert not _destination_action_allowed(Episode(ep.idx,{**ep.raw,'dataset':'bridge'}))
    assert not _destination_action_allowed(Episode(ep.idx,{**ep.raw,'dataset':'fractal'}))


def test_plan_recovers_final_distance_when_initial_geometry_is_prediction():
    ep,masks=fixture()
    ep.instances['cloth']['frame_geometry'][0]['source']='temporal_cv_endpoint_hold'
    plan=build_rule_plan(EpisodeRef('droid',ep.idx),ep,masks)
    assert plan.context['metric_geometry_usable'] is False
    final_metrics=[c for c in plan.candidates if c['subtype']=='destination_direction_plus_metric']
    assert final_metrics and all(c['frame_refs']['frames']==[2] for c in final_metrics)
    assert all(c['metric']['metric_verified'] for c in final_metrics)
    scene_complex=[c for c in plan.candidates if c['slot_id'].startswith('2.2.complex')]
    assert len(scene_complex)==2
    assert all(c['semantic_contract']['generation_mode']=='model_visual_relative' for c in scene_complex)
    assert not any('self_motion' in c['subtype'] for c in plan.candidates)


def test_unverified_calibration_never_yields_metric_candidates():
    ep,masks=fixture();ep.graph['calibration']['publishable']=False
    plan=build_rule_plan(EpisodeRef('droid',ep.idx),ep,masks)
    assert not any('.dist.' in c['slot_id'] for c in plan.candidates)
    assert any('.complex.' in c['slot_id'] for c in plan.candidates)


def test_uncertainty_cannot_define_an_unresolved_landing_region():
    ep,masks=fixture()
    ep.instances['cup__ext2_cam']['center_base']=[.5,.24,0]
    plan=build_rule_plan(EpisodeRef('droid',ep.idx),ep,masks)
    assert not any(c['subtype']=='destination_direction_plus_metric' for c in plan.candidates)
    # No episode rejection and no suppression of measured scene-pair evidence.
    assert plan.eligibility['eligible']
    assert any(c['slot_id'].startswith('2.2.dist') for c in plan.candidates)
