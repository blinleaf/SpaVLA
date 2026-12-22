"""Regression tests for flow-backed temporal scene-graph evidence."""

import logging
import unittest

import numpy as np

from annotator.pipeline.scene_graph.temporal_object_graph import (
    _flow_anchor_candidates,
    _gripper_centers,
    _repair_bracketed_droid_target_mask_holes,
    classify_manipulation_action,
    TemporalTrackingConfig,
    build_image_space_scene_graph,
    build_temporal_scene_analysis,
    metric_scene_graph_rejection,
    minimum_manipulated_direct_observations,
    structural_fallback_scene_graph,
    summarize_mask_timeline,
    validate_scene_graph_v3,
)
from annotator.visualization.episode_objects import TrackedObjectInstance


def _mask(x0, x1, y0=20, y1=30, shape=(64, 64)):
    result = np.zeros(shape, dtype=bool)
    result[y0:y1, x0:x1] = True
    return result


def _instance(instance_id, label, masks, *, score=0.9, display_index=1):
    visible = [index for index, mask in enumerate(masks) if mask is not None]
    return TrackedObjectInstance(
        instance_id=instance_id,
        label=label,
        display_name=f"{label} #1",
        masks=[None if mask is None else mask.copy() for mask in masks],
        scores=[score if mask is not None else 0.0 for mask in masks],
        reference_frame_indices=(visible[0],) if visible else (),
        first_visible_frame=visible[0] if visible else None,
        last_visible_frame=visible[-1] if visible else None,
        identity_confidence=0.5,
        semantic_confidence=score,
        identity_flags=["single_reference_identity"],
        display_index=display_index,
    )


class _StationaryClient:
    def __init__(self):
        self.queries = None

    def track(self, video, queries, **kwargs):
        del kwargs
        self.queries = queries.copy()
        tracks = np.repeat(queries[None, :, 1:3], len(video), axis=0)
        visibility = np.ones(tracks.shape[:2], dtype=bool)
        return tracks, visibility


class _SplitTemporalAnchorClient:
    def __init__(self):
        self.queries = None

    def track(self, video, queries, **kwargs):
        del kwargs
        self.queries = queries.copy()
        tracks = np.repeat(queries[None, :, 1:3], len(video), axis=0)
        visibility = np.ones(tracks.shape[:2], dtype=bool)
        early = queries[:, 0] == 0
        late = queries[:, 0] == len(video) - 1
        visibility[len(video) // 2:, early] = False
        visibility[:len(video) // 2, late] = False
        return tracks, visibility


class _CompetingTemporalAnchorClient:
    """Keep a wrong early warp slightly better covered than the late one."""

    def track(self, video, queries, **kwargs):
        del kwargs
        self.queries = queries.copy()
        tracks = np.repeat(queries[None, :, 1:3], len(video), axis=0)
        visibility = np.ones(tracks.shape[:2], dtype=bool)
        late = np.flatnonzero(queries[:, 0] == len(video) - 1)
        if len(late):
            visibility[-1, late[-1]] = False
        return tracks, visibility


class _OcclusionReappearanceClient:
    def track(self, video, queries, **kwargs):
        del kwargs
        n_frames = len(video)
        tracks = np.repeat(queries[None, :, 1:3], n_frames, axis=0)
        visibility = np.ones(tracks.shape[:2], dtype=bool)
        # The original rectangular block is seeded at t=0 around x=8..16.
        target = (queries[:, 0] == 0) & (queries[:, 1] < 18)
        shifts = [0.0, 12.0, 12.0, 30.0]
        for frame_idx, shift in enumerate(shifts):
            tracks[frame_idx, target, 0] += shift
        visibility[1:3, target] = False
        # The late weak alias is only visible at its t=3 reference.
        alias = (queries[:, 0] == 3) & (queries[:, 1] >= 35)
        visibility[:, alias] = False
        visibility[3, alias] = True
        return tracks, visibility


class _ObjectMotionClient:
    def track(self, video, queries, **kwargs):
        del kwargs
        tracks = np.repeat(queries[None, :, 1:3], len(video), axis=0)
        visibility = np.ones(tracks.shape[:2], dtype=bool)
        # Object anchors use t=0; background points use the middle frame.
        objects = queries[:, 0] == 0
        for frame_idx in range(len(video)):
            tracks[frame_idx, objects, 0] += 0.4 * frame_idx
        return tracks, visibility


class _StrongObjectMotionClient:
    def track(self, video, queries, **kwargs):
        del kwargs
        tracks = np.repeat(queries[None, :, 1:3], len(video), axis=0)
        visibility = np.ones(tracks.shape[:2], dtype=bool)
        objects = queries[:, 0] == 0
        for frame_idx in range(len(video)):
            tracks[frame_idx, objects, 0] += 2.0 * frame_idx
        return tracks, visibility


class _RightObjectMotionClient:
    """Move only the right-hand instance, emulating an occlusion distractor."""

    def track(self, video, queries, **kwargs):
        del kwargs
        tracks = np.repeat(queries[None, :, 1:3], len(video), axis=0)
        visibility = np.ones(tracks.shape[:2], dtype=bool)
        moving = (queries[:, 0] == 0) & (queries[:, 1] >= 32)
        for frame_idx in range(len(video)):
            tracks[frame_idx, moving, 0] += 2.0 * frame_idx
        return tracks, visibility


class _BackgroundOutlierClient:
    def track(self, video, queries, **kwargs):
        del kwargs
        tracks = np.repeat(queries[None, :, 1:3], len(video), axis=0)
        visibility = np.ones(tracks.shape[:2], dtype=bool)
        background = queries[:, 0] == len(video) // 2
        moving = (
            background
            & (queries[:, 1] >= 20) & (queries[:, 1] <= 45)
            & (queries[:, 2] >= 20) & (queries[:, 2] <= 45)
        )
        for frame_idx in range(len(video)):
            tracks[frame_idx, moving, 0] += 4.0 * frame_idx
        return tracks, visibility


class _SurfaceOcclusionMotionClient:
    """Inject apparent motion only into the lower structural surface."""

    def track(self, video, queries, **kwargs):
        del kwargs
        tracks = np.repeat(queries[None, :, 1:3], len(video), axis=0)
        visibility = np.ones(tracks.shape[:2], dtype=bool)
        surface = (queries[:, 0] == 0) & (queries[:, 2] >= 34)
        for frame_idx in range(2, len(video)):
            tracks[frame_idx, surface, 0] += 8.0
        return tracks, visibility


class _PartialManipulationVisibilityClient:
    """Keep only 37.5% of object points visible in the final frame."""

    def track(self, video, queries, **kwargs):
        del kwargs
        tracks = np.repeat(queries[None, :, 1:3], len(video), axis=0)
        visibility = np.ones(tracks.shape[:2], dtype=bool)
        object_indices = np.flatnonzero(queries[:, 0] == 0)
        keep = max(5, int(round(len(object_indices) * 0.375)))
        visibility[-1, object_indices[keep:]] = False
        return tracks, visibility


class TemporalObjectGraphTest(unittest.TestCase):
    def test_droid_target_repairs_only_strictly_bracketed_one_frame_hole(self):
        left = _mask(14, 24)
        right = _mask(16, 26)
        target = _instance("red_cup_01", "red cup", [left, None, right])
        states = [
            {"mask_source": "sam31_observed", "flow_visible_fraction": 1.0},
            {
                "mask_source": "none",
                "flow_visible_fraction": 0.75,
                "flow_collision_instance": None,
            },
            {"mask_source": "sam31_observed", "flow_visible_fraction": 1.0},
        ]

        repaired = _repair_bracketed_droid_target_mask_holes(
            target,
            [left, None, right],
            states,
            [None, None, None],
            (64, 64),
            TemporalTrackingConfig(),
            dataset_name="droid",
            requested_manipulated_object="red cup",
        )

        self.assertEqual(repaired, 1)
        self.assertIsNotNone(target.masks[1])
        self.assertTrue(states[1]["flow_bracketed_short_gap"])
        self.assertEqual(states[1]["flow_bracket_direct_anchors"], [0, 2])

    def test_bracketed_hole_repair_rejects_other_objects_and_collisions(self):
        mask = _mask(14, 24)
        distractor = _instance(
            "blue_bowl_01", "blue bowl", [mask, None, mask],
        )
        states = [
            {"mask_source": "sam31_observed", "flow_visible_fraction": 1.0},
            {
                "mask_source": "none",
                "flow_visible_fraction": 1.0,
                "flow_collision_instance": "red_cup_01",
            },
            {"mask_source": "sam31_observed", "flow_visible_fraction": 1.0},
        ]

        repaired = _repair_bracketed_droid_target_mask_holes(
            distractor,
            [mask, None, mask],
            states,
            [None, None, None],
            (64, 64),
            TemporalTrackingConfig(),
            dataset_name="droid",
            requested_manipulated_object="red cup",
        )

        self.assertEqual(repaired, 0)
        self.assertIsNone(distractor.masks[1])

        target = _instance("red_cup_01", "red cup", [mask, None, mask])
        repaired = _repair_bracketed_droid_target_mask_holes(
            target,
            [mask, None, mask],
            states,
            [None, None, None],
            (64, 64),
            TemporalTrackingConfig(),
            dataset_name="droid",
            requested_manipulated_object="red cup",
        )
        self.assertEqual(repaired, 0)
        self.assertIsNone(target.masks[1])

    def test_calibrated_contact_point_overrides_hand_mask_centroid(self):
        hand = _mask(8, 24, 10, 30)
        points = np.asarray([[41.0, 37.0], [42.0, 38.0]])

        centers = _gripper_centers(points, [hand, hand], 2)

        np.testing.assert_allclose(centers, points)

    def test_sparse_mask_timeline_uses_temporally_separated_flow_anchors(self):
        early = _mask(12, 24)
        late = _mask(18, 30)
        sparse = _instance(
            "orange_can_01",
            "orange can",
            [early, early, None, None, None, None, None, None, late, late],
        )
        anchors = _flow_anchor_candidates(sparse)

        self.assertEqual([item[0] for item in anchors], [0, 9])
        dense = _instance(
            "bowl_01", "bowl", [early.copy() for _ in range(10)],
        )
        self.assertEqual(len(_flow_anchor_candidates(dense)), 1)

    def test_sparse_second_anchor_repairs_late_flow_without_another_rpc(self):
        early = _mask(12, 24)
        late = _mask(18, 30)
        instance = _instance(
            "orange_can_01",
            "orange can",
            [early, None, None, None, None, None, None, None, None, late],
        )
        client = _SplitTemporalAnchorClient()

        analysis = build_temporal_scene_analysis(
            images=[
                np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(10)
            ],
            instances=[instance],
            cotracker_client=client,
            dataset_name="fractal",
        )

        self.assertEqual(set(client.queries[:, 0].astype(int)), {0, 5, 9})
        self.assertTrue(all(mask is not None for mask in instance.masks))
        states = analysis.objects[instance.instance_id].temporal_states
        self.assertEqual(states[2]["flow_anchor_frame"], 0)
        self.assertEqual(states[6]["flow_anchor_frame"], 9)
        self.assertEqual(states[6]["mask_source"], "flow_predicted_visible")

    def test_direct_mask_selects_consistent_temporal_anchor(self):
        early = _mask(6, 16)
        late = _mask(38, 48)
        instance = _instance(
            "orange_can_01", "orange can",
            [early, None, None, None, None, None, None, None, None, late],
        )
        client = _CompetingTemporalAnchorClient()

        analysis = build_temporal_scene_analysis(
            images=[
                np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(10)
            ],
            instances=[instance],
            cotracker_client=client,
            dataset_name="fractal",
        )

        state = analysis.objects[instance.instance_id].temporal_states[-1]
        self.assertEqual(state["flow_anchor_frame"], 9)
        self.assertEqual(state["mask_source"], "sam31_observed")
        self.assertTrue(state["flow_consistent"])
        np.testing.assert_array_equal(instance.masks[-1], late)

    def test_action_policy_handles_dataset_inflections(self):
        self.assertEqual(
            classify_manipulation_action(
                "cabinet door", "closing the cabinet door",
            ),
            "articulated",
        )
        self.assertEqual(
            classify_manipulation_action(
                "black pellets", "sweeping the pellets into a pile",
            ),
            "aggregate",
        )
        self.assertEqual(
            classify_manipulation_action(
                "metal pot", "end effector reaching pot or pan",
            ),
            "reach",
        )
        self.assertEqual(
            classify_manipulation_action(
                "upper shelf", "move the cup within reach of the shelf",
            ),
            "free_rigid",
        )
        self.assertEqual(
            classify_manipulation_action(
                "orange power switch", "Switch off the extension cord",
            ),
            "articulated",
        )
        self.assertEqual(
            classify_manipulation_action(
                "gray faucet handle", "Turn the tap to the left",
            ),
            "articulated",
        )
        self.assertEqual(
            classify_manipulation_action(
                "metal faucet spout", "Move the faucet to the right",
            ),
            "articulated",
        )
        self.assertEqual(
            classify_manipulation_action(
                "faucet spout", "Slide the spout to the right",
            ),
            "articulated",
        )
        # Faucet-shaped loose objects remain ordinary rigid objects unless the
        # instruction explicitly requests a joint/state-changing action.
        self.assertEqual(
            classify_manipulation_action(
                "toy faucet", "Move the toy faucet to the right",
            ),
            "free_rigid",
        )
        self.assertEqual(
            classify_manipulation_action(
                "blue shirt", "Fold the blue shirt",
            ),
            "deformable",
        )
        self.assertEqual(
            classify_manipulation_action(
                "gray hoodie", "Put the hoodie on the couch",
            ),
            "deformable",
        )
        self.assertEqual(
            classify_manipulation_action(
                "white rag", "Pick the rag up and put it on the counter",
            ),
            "deformable",
        )
        self.assertEqual(
            classify_manipulation_action(
                "gray curtain panel", "Draw the curtain",
            ),
            "deformable",
        )
        self.assertEqual(
            classify_manipulation_action(
                "green lidded bucket", "Push the bucket to the right",
            ),
            "free_rigid",
        )
        self.assertEqual(
            classify_manipulation_action(
                "paper towel roll", "Put the paper towel roll in the container",
            ),
            "free_rigid",
        )
        self.assertEqual(
            classify_manipulation_action(
                "white charger cable", "Lay the charger across the board",
            ),
            "deformable",
        )

    def test_mask_timeline_accepts_direct_secondary_fixed_view_visibility(self):
        summary = summarize_mask_timeline([
            {
                "frame_idx": 0,
                "mask_source": "sam31_observed",
                "visibility_state": "visible",
            },
            {
                "frame_idx": 1,
                "mask_source": "none",
                "visibility_state": "tracking_lost",
                "cross_view_observed": True,
                "secondary_fixed_view_direct_observed": True,
                "secondary_fixed_view_camera": "ext2_cam",
            },
        ])

        segmentation = summary["segmentation"]
        self.assertEqual(segmentation["cross_view_observed_frames"], 1)
        self.assertEqual(segmentation["missing_visible_frames"], 0)
        self.assertEqual(
            summary["temporal_states"][1]["publication_visibility_state"],
            "visible_in_secondary_fixed_view",
        )

    def test_mask_timeline_accepts_verified_recovery_occlusion_without_pixels(self):
        summary = summarize_mask_timeline([
            {
                "frame_idx": 0,
                "mask_source": "sam31_observed",
                "visibility_state": "visible",
            },
            {
                "frame_idx": 1,
                "mask_source": "none",
                "visibility_state": "tracking_lost",
                "target_recovery_occlusion_verified": True,
                "target_recovery_occlusion_reason": (
                    "closed_gripper_between_verified_endpoints"
                ),
                "flow_collision_instance": None,
            },
            {
                "frame_idx": 2,
                "mask_source": "none",
                "visibility_state": "tracking_lost",
                "target_recovery_occlusion_verified": True,
                "flow_collision_instance": "other_object_01",
            },
            {
                "frame_idx": 3,
                "mask_source": "sam31_observed",
                "visibility_state": "visible",
            },
        ])

        segmentation = summary["segmentation"]
        self.assertEqual(
            segmentation["verified_recovery_occlusion_frames"], 1,
        )
        self.assertEqual(segmentation["missing_visible_frames"], 1)
        self.assertEqual(
            summary["temporal_states"][1]["publication_visibility_state"],
            "interaction_occluded",
        )
        self.assertIsNone(
            summary["temporal_states"][2].get(
                "publication_visibility_state"
            )
        )

    def test_background_flow_outliers_become_unassigned_motion_rois(self):
        images = [
            np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)
        ]
        stable_mask = np.zeros((64, 64), dtype=bool)
        stable_mask[2:12, 2:12] = True
        instance = _instance(
            "bowl_01", "bowl", [stable_mask.copy() for _ in images],
        )

        analysis = build_temporal_scene_analysis(
            images=images,
            instances=[instance],
            cotracker_client=_BackgroundOutlierClient(),
            dataset_name="bridge",
        )

        proposals = analysis.motion_policy["unassigned_motion_proposals"]
        tracks = analysis.motion_policy["unassigned_motion_tracks"]
        self.assertGreater(len(proposals), 0)
        self.assertGreater(len(tracks), 0)
        self.assertLessEqual(len(tracks), 3)
        self.assertTrue(all(
            item["source"] == "cotracker_unassigned_residual"
            and item.get("episode_track_id")
            and 0 <= item["frame_idx"] < len(images)
            for item in proposals
        ))

    def test_mask_timeline_accepts_only_bounded_occlusion_transitions(self):
        summary = summarize_mask_timeline([
            {
                "frame_idx": 0,
                "mask_source": "sam31_observed",
                "visibility_state": "visible",
                "flow_visible_fraction": 1.0,
            },
            {
                "frame_idx": 1,
                "mask_source": "sam31_observed",
                "visibility_state": "partially_occluded",
                "flow_visible_fraction": 0.5,
                "robot_occluded": True,
            },
            {
                "frame_idx": 2,
                "mask_source": "none",
                "visibility_state": "tracking_lost",
                "flow_visible_fraction": 0.3125,
            },
            {
                "frame_idx": 3,
                "mask_source": "flow_predicted_occluded",
                "visibility_state": "tracking_lost",
                "flow_visible_fraction": 0.5,
            },
            {
                "frame_idx": 4,
                "mask_source": "none",
                "visibility_state": "tracking_lost",
                "flow_visible_fraction": 0.125,
                "flow_collision_instance": "distractor_01",
            },
            {
                "frame_idx": 5,
                "mask_source": "none",
                "visibility_state": "partially_occluded",
                "flow_visible_fraction": 0.5,
                "flow_collision_instance": "destination_01",
                "robot_occluded": True,
            },
        ])

        segmentation = summary["segmentation"]
        self.assertEqual(segmentation["flow_occluded_frames"], 1)
        self.assertEqual(
            segmentation["temporal_occlusion_transition_frames"], 1,
        )
        self.assertEqual(segmentation["maskless_occluded_frames"], 3)
        self.assertEqual(segmentation["missing_visible_frames"], 1)
        self.assertTrue(
            summary["temporal_states"][2]["occlusion_transition_inferred"],
        )
        self.assertEqual(
            summary["temporal_states"][2]["visibility_state"],
            "tracking_lost",
        )
        self.assertEqual(
            summary["temporal_states"][5]["publication_visibility_state"],
            "occluded",
        )
        self.assertNotIn(
            "occlusion_transition_inferred", summary["temporal_states"][5],
        )

    def test_mask_timeline_does_not_bridge_four_frame_boundary(self):
        summary = summarize_mask_timeline([
            {
                "frame_idx": 0,
                "mask_source": "flow_predicted_occluded",
                "visibility_state": "tracking_lost",
                "flow_visible_fraction": 0.5,
            },
            {
                "frame_idx": 1,
                "mask_source": "sam31_observed",
                "visibility_state": "visible",
                "flow_visible_fraction": 1.0,
            },
            {
                "frame_idx": 2,
                "mask_source": "sam31_observed",
                "visibility_state": "visible",
                "flow_visible_fraction": 1.0,
            },
            {
                "frame_idx": 3,
                "mask_source": "sam31_observed",
                "visibility_state": "visible",
                "flow_visible_fraction": 1.0,
            },
            {
                "frame_idx": 4,
                "mask_source": "none",
                "visibility_state": "tracking_lost",
                "flow_visible_fraction": 0.125,
            },
        ])

        self.assertEqual(
            summary["segmentation"]["missing_visible_frames"], 1,
        )
        self.assertNotIn(
            "occlusion_transition_inferred", summary["temporal_states"][4],
        )

    def test_mask_timeline_fills_only_bilateral_single_robot_occlusion_hole(self):
        states = [
            {
                "frame_idx": 0,
                "mask_source": "none",
                "visibility_state": "fully_occluded",
                "flow_visible_fraction": 0.25,
                "robot_occluded": True,
            },
            {
                "frame_idx": 1,
                "mask_source": "none",
                "visibility_state": "tracking_lost",
                "flow_visible_fraction": 0.375,
                "robot_occluded": False,
            },
            {
                "frame_idx": 2,
                "mask_source": "none",
                "visibility_state": "partially_occluded",
                "flow_visible_fraction": 0.375,
                "robot_occluded": True,
            },
        ]

        summary = summarize_mask_timeline(states)

        self.assertEqual(
            summary["segmentation"]["robot_occlusion_hole_frames"], 1,
        )
        self.assertEqual(
            summary["segmentation"]["missing_visible_frames"], 0,
        )
        self.assertTrue(
            summary["temporal_states"][1]["robot_occlusion_hole_inferred"],
        )
        self.assertEqual(
            summary["temporal_states"][1][
                "robot_occlusion_hole_bracket_frames"
            ],
            [0, 2],
        )

        states[1]["flow_collision_instance"] = "other_object_01"
        collision = summarize_mask_timeline(states)
        self.assertEqual(
            collision["segmentation"]["robot_occlusion_hole_frames"], 0,
        )
        self.assertEqual(
            collision["segmentation"]["missing_visible_frames"], 1,
        )

    def test_mask_timeline_accepts_bracketed_active_grasp_occlusion(self):
        states = []
        for frame_idx in range(12):
            source = "sam31_observed"
            interaction = "none"
            visibility = "visible"
            visible_fraction = 1.0
            if 4 <= frame_idx <= 7:
                source = "none"
                interaction = "actively_manipulated"
                visibility = "tracking_lost"
                visible_fraction = 0.5
            state = {
                "frame_idx": frame_idx,
                "mask_source": source,
                "visibility_state": visibility,
                "flow_visible_fraction": visible_fraction,
                "interaction_state": interaction,
            }
            if frame_idx == 4:
                state["robot_occluded"] = True
                state["visibility_state"] = "partially_occluded"
            states.append(state)

        summary = summarize_mask_timeline(states)
        segmentation = summary["segmentation"]
        self.assertEqual(segmentation["interaction_occlusion_frames"], 4)
        self.assertEqual(segmentation["maskless_occluded_frames"], 4)
        self.assertEqual(segmentation["missing_visible_frames"], 0)
        for frame_idx in range(4, 8):
            state = summary["temporal_states"][frame_idx]
            self.assertTrue(state["interaction_occlusion_inferred"])
            self.assertEqual(
                state["publication_visibility_state"],
                "interaction_occluded",
            )
            self.assertEqual(
                state["interaction_occlusion_mask_boundaries"], [3, 8],
            )
            self.assertEqual(
                state["interaction_occlusion_direct_anchors"], [3, 8],
            )

    def test_mask_timeline_rejects_unbracketed_or_passive_gap(self):
        for right_anchor, interaction in (
            (False, "actively_manipulated"),
            (True, "passively_moved"),
        ):
            states = [
                {
                    "frame_idx": 0,
                    "mask_source": "sam31_observed",
                    "visibility_state": "visible",
                    "flow_visible_fraction": 1.0,
                    "interaction_state": "none",
                },
                *[
                    {
                        "frame_idx": frame_idx,
                        "mask_source": "none",
                        "visibility_state": "tracking_lost",
                        "flow_visible_fraction": 0.25,
                        "interaction_state": interaction,
                    }
                    for frame_idx in range(1, 4)
                ],
                {
                    "frame_idx": 4,
                    "mask_source": (
                        "sam31_observed" if right_anchor else "none"
                    ),
                    "visibility_state": (
                        "visible" if right_anchor else "tracking_lost"
                    ),
                    "flow_visible_fraction": 1.0 if right_anchor else 0.25,
                    "interaction_state": "none",
                },
            ]
            summary = summarize_mask_timeline(states)
            self.assertEqual(
                summary["segmentation"]["interaction_occlusion_frames"], 0,
            )
            self.assertGreater(
                summary["segmentation"]["missing_visible_frames"], 0,
            )

    def test_direct_mask_anchor_floor_is_eight_percent(self):
        self.assertEqual(minimum_manipulated_direct_observations(5), 2)
        self.assertEqual(minimum_manipulated_direct_observations(45), 4)
        self.assertEqual(minimum_manipulated_direct_observations(76), 7)

    def setUp(self):
        self.frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(4)]

    def test_query_count_is_hard_capped(self):
        instances = []
        for index in range(30):
            x0 = 1 + (index % 10) * 6
            y0 = 1 + (index // 10) * 18
            mask = _mask(x0, min(x0 + 5, 64), y0, min(y0 + 8, 64))
            instances.append(_instance(
                f"object_{index:02d}", f"object {index}",
                [mask] * 4, display_index=index + 1,
            ))
        client = _StationaryClient()
        analysis = build_temporal_scene_analysis(
            images=self.frames,
            instances=instances,
            cotracker_client=client,
            dataset_name="bridge",
            logger=logging.getLogger(__name__),
        )
        self.assertLessEqual(analysis.query_count, 384)
        self.assertEqual(len(client.queries), analysis.query_count)
        self.assertGreater(analysis.background_point_count, 0)

    def test_consistent_partial_flow_repairs_gripper_covered_object(self):
        base = _mask(16, 32, 20, 32)
        instance = _instance(
            "apple_01", "apple", [base, None, None],
        )
        analysis = build_temporal_scene_analysis(
            images=[np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(3)],
            instances=[instance],
            cotracker_client=_PartialManipulationVisibilityClient(),
            dataset_name="fractal",
            task_instruction="pick apple",
            requested_manipulated_object="apple",
        )
        state = analysis.objects["apple_01"].temporal_states[-1]
        self.assertEqual(state["mask_source"], "flow_predicted_visible")
        self.assertIsNotNone(instance.masks[-1])
        self.assertGreaterEqual(int(instance.masks[-1].sum()), 20)

    def test_static_object_keeps_amodal_consensus_under_partial_robot_occlusion(self):
        frames = [
            np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)
        ]
        full = _mask(16, 36, 18, 34)
        partial = full.copy()
        partial[:, 26:] = False
        raw_timeline = [
            full.copy(), full.copy(), partial.copy(), partial.copy(),
            full.copy(), full.copy(),
        ]
        robot_masks = [None] * 6
        for frame_idx in (2, 3):
            robot = np.zeros((64, 64), dtype=bool)
            robot[14:38, 25:38] = True
            robot_masks[frame_idx] = robot
        instance = _instance("metal_pot_01", "metal pot", raw_timeline)

        analysis = build_temporal_scene_analysis(
            images=frames,
            instances=[instance],
            cotracker_client=_StationaryClient(),
            dataset_name="bridge",
            robot_occluder_masks=robot_masks,
            robot_occluder_source="sam31_sparse_video_propagation+eef_union",
        )

        self.assertEqual(analysis.manipulated_objects, [])
        self.assertEqual(len(instance.amodal_masks), 6)
        for amodal in instance.amodal_masks:
            np.testing.assert_array_equal(amodal, full)
        np.testing.assert_array_equal(instance.raw_masks[2], partial)
        self.assertFalse(np.logical_and(instance.masks[2], robot_masks[2]).any())
        states = analysis.objects["metal_pot_01"].temporal_states
        self.assertTrue(all(state["state_frozen"] for state in states))
        self.assertEqual(states[2]["visibility_state"], "partially_occluded")
        self.assertEqual(
            states[2]["amodal_mask_source"], "static_episode_consensus",
        )
        self.assertEqual(
            states[2]["pose_source"], "static_episode_consensus",
        )
        self.assertGreater(states[2]["occlusion_fraction"], 0.0)
        self.assertEqual(
            analysis.motion_policy["robot_occlusion_policy"]["mask_source"],
            "sam31_sparse_video_propagation+eef_union",
        )

    def test_requested_target_is_never_frozen_when_flow_selection_is_weak(self):
        mask = _mask(12, 28, 18, 32)
        instance = _instance(
            "red_plastic_object_01", "red plastic object", [mask] * 6,
        )
        analysis = build_temporal_scene_analysis(
            images=[np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)],
            instances=[instance],
            cotracker_client=_StationaryClient(),
            dataset_name="bridge",
            requested_manipulated_object="red plastic object",
        )

        self.assertEqual(analysis.manipulated_objects, [])
        self.assertEqual(instance.amodal_masks, [])
        self.assertTrue(all(
            not state["state_frozen"]
            for state in analysis.objects[instance.instance_id].temporal_states
        ))
        self.assertEqual(
            analysis.motion_policy["requested_target_static_exclusions"],
            [instance.instance_id],
        )

    def test_verified_target_preference_reclaims_single_object_budget(self):
        frames = [
            np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)
        ]
        target_mask = _mask(10, 22, 18, 32)
        distractor_mask = _mask(38, 50, 18, 32)

        def make_instances():
            return [
                _instance(
                    "red_cube_01", "red cube", [target_mask] * len(frames),
                ),
                _instance(
                    "clear_container_01", "clear container",
                    [distractor_mask] * len(frames), display_index=2,
                ),
            ]

        ordinary_instances = make_instances()
        ordinary = build_temporal_scene_analysis(
            images=frames,
            instances=ordinary_instances,
            cotracker_client=_RightObjectMotionClient(),
            dataset_name="droid",
            task_instruction="put the red cube in the bowl",
            requested_manipulated_object="red cube",
        )
        self.assertEqual(
            ordinary.manipulated_objects, ["clear_container_01"],
        )

        preferred_instances = make_instances()
        preferred = build_temporal_scene_analysis(
            images=frames,
            instances=preferred_instances,
            cotracker_client=_RightObjectMotionClient(),
            dataset_name="droid",
            task_instruction="put the red cube in the bowl",
            requested_manipulated_object="red cube",
            preferred_manipulated_instance_ids=["red_cube_01"],
        )

        self.assertEqual(preferred.manipulated_objects, ["red_cube_01"])
        self.assertTrue(all(
            state["state_frozen"]
            for state in preferred.objects[
                "clear_container_01"
            ].temporal_states
        ))
        self.assertFalse(any(
            state["state_frozen"]
            for state in preferred.objects["red_cube_01"].temporal_states
        ))

    def test_surface_consensus_uses_lowest_overlap_frames_when_arm_never_leaves(self):
        full = np.zeros((64, 64), dtype=bool)
        full[16:52, 4:60] = True
        robot_masks = []
        raw_masks = []
        for frame_idx, x0 in enumerate((8, 16, 24, 32, 40, 48)):
            robot = np.zeros_like(full)
            robot[8:58, x0:x0 + 10] = True
            robot_masks.append(robot)
            raw_masks.append(np.logical_and(full, ~robot))
        instance = _instance("white_surface_01", "white surface", raw_masks)

        analysis = build_temporal_scene_analysis(
            images=[np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)],
            instances=[instance],
            cotracker_client=_StationaryClient(),
            dataset_name="bridge",
            robot_occluder_masks=robot_masks,
            robot_occluder_source="sam31_sparse_video_propagation+eef_union",
        )

        self.assertEqual(instance.motion_state, "static")
        self.assertEqual(len(instance.amodal_masks), 6)
        np.testing.assert_array_equal(instance.amodal_masks[0], full)
        for frame_idx in range(6):
            self.assertFalse(np.logical_and(
                instance.masks[frame_idx], robot_masks[frame_idx],
            ).any())
        self.assertNotIn(
            "static_consensus_unavailable", instance.identity_flags,
        )
        self.assertTrue(all(
            state["state_frozen"]
            for state in analysis.objects[instance.instance_id].temporal_states
        ))

    def test_dynamic_visible_layer_clips_robot_without_freezing_raw_mask(self):
        base = _mask(12, 34, 18, 34)
        robot = np.zeros((64, 64), dtype=bool)
        robot[12:40, 25:42] = True
        robot_masks = [None, robot, None, None]
        instance = _instance("blue_cloth_01", "blue cloth", [base] * 4)

        analysis = build_temporal_scene_analysis(
            images=self.frames,
            instances=[instance],
            cotracker_client=_StrongObjectMotionClient(),
            dataset_name="bridge",
            task_instruction="move the blue cloth",
            requested_manipulated_object="blue cloth",
            robot_occluder_masks=robot_masks,
        )

        self.assertIn(instance.instance_id, analysis.manipulated_objects)
        self.assertEqual(instance.amodal_masks, [])
        self.assertTrue(np.logical_and(instance.raw_masks[1], robot).any())
        self.assertFalse(np.logical_and(instance.masks[1], robot).any())
        state = analysis.objects[instance.instance_id].temporal_states[1]
        self.assertFalse(state["state_frozen"])
        self.assertEqual(state["visible_mask_source"], "robot_clipped_visible")
        self.assertTrue(state["published_visible_mask"])
        self.assertGreater(state["occlusion_fraction"], 0.0)

    def test_occlusion_and_cross_label_reappearance_keep_original_id(self):
        target = _instance(
            "rectangular_block_03", "rectangular block",
            [_mask(8, 16), None, None, None], display_index=9,
        )
        occluder = _instance(
            "blue_cube_02", "blue cube",
            [_mask(20, 32)] * 4, display_index=2,
        )
        alias = _instance(
            "blue_cube_03", "blue block",
            [None, None, None, _mask(38, 50)], display_index=3,
        )
        instances = [target, occluder, alias]
        analysis = build_temporal_scene_analysis(
            images=self.frames,
            instances=instances,
            cotracker_client=_OcclusionReappearanceClient(),
            dataset_name="bridge",
            task_instruction="move the rectangular block",
        )
        self.assertEqual(
            [instance.instance_id for instance in instances],
            ["rectangular_block_03", "blue_cube_02"],
        )
        self.assertEqual(target.display_index, 9)
        self.assertEqual(
            analysis.identity_aliases["blue_cube_03"],
            "rectangular_block_03",
        )
        self.assertTrue(target.masks[3].any())
        states = analysis.objects["rectangular_block_03"].temporal_states
        self.assertFalse(states[1]["observed"])
        self.assertEqual(states[1]["visibility_state"], "fully_occluded")
        self.assertIn("blue_cube_02", states[1]["occluded_by"])
        self.assertTrue(states[3]["observed"])
        self.assertEqual(states[3]["observation_source"], "flow_reidentified")
        edge = next(
            edge for edge in analysis.occlusion_edges
            if edge["source"] == "blue_cube_02"
            and edge["target"] == "rectangular_block_03"
        )
        self.assertFalse(edge["trusted"])
        self.assertTrue(all(
            sample["visible_fraction"] < 0.60
            for sample in edge["samples"]
        ))
        self.assertTrue(all(
            sample["hidden_track_overlap"] >= 0.15
            for sample in edge["samples"]
        ))

    def test_bbox_overlap_without_flow_visibility_loss_is_not_occlusion(self):
        target = _instance(
            "red_block_01", "red block", [_mask(8, 20)] * 4,
        )
        overlapping = _instance(
            "blue_block_01", "blue block", [_mask(14, 26)] * 4,
            display_index=2,
        )
        analysis = build_temporal_scene_analysis(
            images=self.frames,
            instances=[target, overlapping],
            cotracker_client=_StationaryClient(),
            dataset_name="bridge",
        )
        self.assertEqual(analysis.occlusion_edges, [])
        self.assertTrue(all(
            not state["occluded_by"]
            for state in analysis.objects["red_block_01"].temporal_states
        ))

    def test_flow_overlap_cannot_merge_object_into_structural_surface(self):
        target = _instance(
            "rectangular_block_03", "rectangular block",
            [_mask(8, 16), None, None, None], display_index=9,
        )
        false_alias = _instance(
            "wooden_table_02", "wooden table",
            [None, None, None, _mask(38, 50)], display_index=10,
        )
        instances = [target, false_alias]
        analysis = build_temporal_scene_analysis(
            images=self.frames,
            instances=instances,
            cotracker_client=_OcclusionReappearanceClient(),
            dataset_name="bridge",
        )
        self.assertEqual(analysis.identity_aliases, {})
        self.assertEqual(
            [instance.instance_id for instance in instances],
            ["rectangular_block_03", "wooden_table_02"],
        )
        self.assertIsNone(target.masks[3])
        self.assertTrue(false_alias.masks[3].any())

    def test_flow_contained_by_large_tray_is_not_identity_collision(self):
        target_mask = _mask(8, 16)
        tray_mask = np.zeros((64, 64), dtype=bool)
        tray_mask[5:58, 2:62] = True
        target = _instance(
            "black_pellets_01", "black pellets",
            [target_mask, None, None, None], display_index=9,
        )
        tray = _instance(
            "white_plastic_tray_01", "white plastic tray",
            [tray_mask.copy() for _ in range(4)], display_index=10,
        )

        analysis = build_temporal_scene_analysis(
            images=self.frames,
            instances=[target, tray],
            cotracker_client=_StationaryClient(),
            dataset_name="bridge",
        )

        self.assertTrue(all(mask is not None for mask in target.masks))
        for state in analysis.objects[target.instance_id].temporal_states[1:]:
            self.assertEqual(state["mask_source"], "flow_predicted_visible")
            self.assertIsNone(state["flow_collision_instance"])
            self.assertEqual(
                state["flow_nested_overlap_instance"], tray.instance_id,
            )
            self.assertGreaterEqual(state["flow_nested_overlap"], 0.99)

    def test_unmentioned_passive_cloth_can_be_a_nested_support(self):
        target_mask = _mask(8, 16)
        cloth_mask = np.zeros((64, 64), dtype=bool)
        cloth_mask[5:58, 2:62] = True

        def analyse(task):
            target = _instance(
                "black_marker_01", "black marker",
                [target_mask.copy(), None, None, None], display_index=9,
            )
            cloth = _instance(
                "blue_cloth_01", "blue cloth",
                [cloth_mask.copy() for _ in range(4)], display_index=10,
            )
            result = build_temporal_scene_analysis(
                images=self.frames,
                instances=[target, cloth],
                cotracker_client=_StationaryClient(),
                dataset_name="droid",
                task_instruction=task,
                requested_manipulated_object="black marker",
            )
            return target, cloth, result

        target, cloth, analysis = analyse(
            "pick the marker and put it in the bowl",
        )
        self.assertTrue(all(mask is not None for mask in target.masks))
        for state in analysis.objects[target.instance_id].temporal_states[1:]:
            self.assertIsNone(state["flow_collision_instance"])
            self.assertEqual(
                state["flow_nested_overlap_instance"], cloth.instance_id,
            )

        wrapped, cloth, wrapped_analysis = analyse(
            "wrap the black marker in the blue cloth",
        )
        self.assertTrue(any(mask is None for mask in wrapped.masks[1:]))
        self.assertTrue(any(
            state["flow_collision_instance"] == cloth.instance_id
            for state in wrapped_analysis.objects[
                wrapped.instance_id
            ].temporal_states[1:]
        ))

    def test_generic_suffix_cannot_merge_distinct_concrete_categories(self):
        target = _instance(
            "green_broccoli_piece_01", "green broccoli piece",
            [_mask(8, 16), None, None, None], display_index=1,
        )
        false_alias = _instance(
            "green_cabbage_toy_01", "green cabbage toy",
            [None, None, None, _mask(38, 50)], display_index=2,
        )
        instances = [target, false_alias]
        analysis = build_temporal_scene_analysis(
            images=self.frames,
            instances=instances,
            cotracker_client=_OcclusionReappearanceClient(),
            dataset_name="bridge",
        )
        self.assertEqual(analysis.identity_aliases, {})
        self.assertEqual(len(instances), 2)
        self.assertIsNone(target.masks[3])
        self.assertTrue(false_alias.masks[3].any())
        state = analysis.objects[target.instance_id].temporal_states[3]
        self.assertEqual(
            state["flow_collision_instance"], false_alias.instance_id,
        )
        self.assertGreaterEqual(state["flow_collision_overlap"], 0.5)

    def test_flow_replaces_single_frame_sam_drift_without_extra_request(self):
        stable = _mask(8, 18)
        drifted = _mask(42, 54)
        target = _instance(
            "blue_block_01", "blue block",
            [stable, drifted, stable, stable],
        )
        client = _StationaryClient()
        analysis = build_temporal_scene_analysis(
            images=self.frames,
            instances=[target],
            cotracker_client=client,
            dataset_name="bridge",
        )
        np.testing.assert_array_equal(target.masks[1], stable)
        state = analysis.objects[target.instance_id].temporal_states[1]
        self.assertEqual(state["mask_source"], "flow_fused")
        self.assertFalse(state["flow_consistent"])
        self.assertEqual(client.queries.shape[0], analysis.query_count)

    def test_reviewed_direct_mask_wins_over_inconsistent_flow(self):
        stable = _mask(8, 18)
        reviewed_motion = _mask(36, 48)
        target = _instance(
            "blue_block_01", "blue block",
            [stable, reviewed_motion, stable, stable],
        )
        target.identity_flags.extend([
            "robointer_human_reviewed_sam2_direct_mask",
            "reviewed_mask_intersected_with_droid_gt_depth",
        ])
        target.recovery_diagnostics = {
            "reviewed_direct_frame_indices": [1],
        }

        analysis = build_temporal_scene_analysis(
            images=self.frames,
            instances=[target],
            cotracker_client=_StationaryClient(),
            dataset_name="droid",
            requested_manipulated_object="blue block",
        )

        np.testing.assert_array_equal(target.raw_masks[1], reviewed_motion)
        np.testing.assert_array_equal(target.masks[1], reviewed_motion)
        state = analysis.objects[target.instance_id].temporal_states[1]
        self.assertEqual(state["mask_source"], "sam31_observed")
        self.assertTrue(state["observed"])
        self.assertFalse(state["flow_consistent"])

    def test_dataset_sparse_prior_uses_one_or_three_objects(self):
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(5)]

        def make_instances():
            result = []
            for index, x0 in enumerate((4, 18, 32, 46), start=1):
                mask = _mask(x0, x0 + 8)
                result.append(_instance(
                    f"item_{index:02d}", f"item {index}",
                    [mask] * 5, display_index=index,
                ))
            return result

        ordinary = build_temporal_scene_analysis(
            images=frames,
            instances=make_instances(),
            cotracker_client=_ObjectMotionClient(),
            dataset_name="bridge",
        )
        fractal = build_temporal_scene_analysis(
            images=frames,
            instances=make_instances(),
            cotracker_client=_ObjectMotionClient(),
            dataset_name="fractal",
        )
        self.assertEqual(len(ordinary.manipulated_objects), 1)
        self.assertEqual(len(fractal.manipulated_objects), 3)
        self.assertEqual(
            ordinary.motion_policy["default_episode_dynamic_budget"], 1,
        )
        self.assertEqual(
            ordinary.motion_policy["maximum_episode_dynamic_objects"], 1,
        )
        self.assertEqual(
            fractal.motion_policy["default_episode_dynamic_budget"], 3,
        )
        self.assertTrue(all(
            segment["primary_instance_id"] is None
            or isinstance(segment["primary_instance_id"], str)
            for segment in fractal.active_object_segments
        ))

    def test_explicit_plural_droid_task_raises_budget_without_changing_cap(self):
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(5)]
        instances = []
        for index, (instance_id, label, x0) in enumerate((
            ("copper_can_01", "copper can", 4),
            ("silver_can_01", "silver can", 20),
            ("white_bin_01", "white bin", 38),
        ), start=1):
            instances.append(_instance(
                instance_id,
                label,
                [_mask(x0, x0 + 8)] * len(frames),
                display_index=index,
            ))
        analysis = build_temporal_scene_analysis(
            images=frames,
            instances=instances,
            cotracker_client=_ObjectMotionClient(),
            dataset_name="droid",
            task_instruction=(
                "pick up the two cans and put them in the bin one by one"
            ),
            requested_manipulated_object="copper can",
        )
        self.assertEqual(
            analysis.motion_policy["default_episode_dynamic_budget"], 3,
        )
        self.assertEqual(
            analysis.motion_policy["maximum_episode_dynamic_objects"], 3,
        )
        self.assertTrue(
            analysis.motion_policy["explicit_multistage_task"]["enabled"]
        )
        self.assertLessEqual(len(analysis.manipulated_objects), 3)

    def test_visual_object_list_contract_caps_plural_droid_task_to_one(self):
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(5)]
        instances = []
        for index, (instance_id, label, x0) in enumerate((
            ("copper_can_01", "copper can", 4),
            ("silver_can_01", "silver can", 20),
            ("white_bin_01", "white bin", 38),
        ), start=1):
            instances.append(_instance(
                instance_id,
                label,
                [_mask(x0, x0 + 8)] * len(frames),
                display_index=index,
            ))
        analysis = build_temporal_scene_analysis(
            images=frames,
            instances=instances,
            cotracker_client=_ObjectMotionClient(),
            dataset_name="droid",
            task_instruction=(
                "pick up the two cans and put them in the bin one by one"
            ),
            requested_manipulated_object="copper can",
            maximum_operated_objects=1,
        )
        self.assertEqual(
            analysis.motion_policy["maximum_episode_dynamic_objects"], 1,
        )
        self.assertEqual(
            analysis.motion_policy["maximum_episode_dynamic_objects_source"],
            "caller_contract",
        )
        self.assertFalse(
            analysis.motion_policy["explicit_multistage_task"]["enabled"]
        )
        self.assertEqual(len(analysis.manipulated_objects), 1)

    def test_fractal_manipulator_is_excluded_and_motion_is_capped(self):
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
        labels = (
            ("black_gripper_01", "black gripper"),
            ("red_block_01", "red block"),
            ("blue_block_01", "blue block"),
            ("green_block_01", "green block"),
            ("yellow_block_01", "yellow block"),
        )
        instances = []
        for index, (instance_id, label) in enumerate(labels):
            x0 = 2 + 9 * index
            masks = [
                _mask(x0 + 2 * frame_idx, x0 + 6 + 2 * frame_idx)
                for frame_idx in range(len(frames))
            ]
            instances.append(_instance(
                instance_id, label, masks, display_index=index + 1,
            ))
        analysis = build_temporal_scene_analysis(
            images=frames,
            instances=instances,
            cotracker_client=_StrongObjectMotionClient(),
            dataset_name="fractal",
        )
        self.assertLessEqual(len(analysis.manipulated_objects), 3)
        self.assertNotIn("black_gripper_01", analysis.manipulated_objects)
        self.assertIn(
            "black_gripper_01",
            analysis.motion_policy["manipulator_excluded_instances"],
        )
        self.assertEqual(
            analysis.motion_policy["maximum_episode_dynamic_objects"], 3,
        )

    def test_robot_occlusion_does_not_promote_surface_over_folding_cloth(self):
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(8)]
        cloth_masks = [
            _mask(8, 18, 20, 28) if frame_idx < 4
            else _mask(8, 26, 20, 26)
            for frame_idx in range(len(frames))
        ]
        arm_masks = [None] * len(frames)
        for frame_idx in (3, 4):
            arm_masks[frame_idx] = _mask(22, 30, 12, 55)
        base_surface = _mask(2, 62, 35, 55)
        surface_masks = []
        for frame_idx in range(len(frames)):
            surface = base_surface.copy()
            if arm_masks[frame_idx] is not None:
                surface &= ~arm_masks[frame_idx]
            surface_masks.append(surface)

        cloth = _instance(
            "blue_cloth_01", "blue cloth", cloth_masks,
        )
        surface = _instance(
            "white_surface_01", "white surface", surface_masks,
            display_index=2,
        )
        analysis = build_temporal_scene_analysis(
            images=frames,
            instances=[cloth, surface],
            cotracker_client=_SurfaceOcclusionMotionClient(),
            dataset_name="bridge",
            task_instruction="fold the blue cloth",
            requested_manipulated_object="blue cloth",
            eef_masks=arm_masks,
            config=TemporalTrackingConfig(
                robot_mask_dilation_diagonal=0.03,
            ),
        )

        self.assertEqual(analysis.manipulated_objects, ["blue_cloth_01"])
        cloth_evidence = analysis.objects["blue_cloth_01"].motion_evidence
        self.assertTrue(cloth_evidence["raw_deforming"])
        self.assertGreaterEqual(
            cloth_evidence["deformation_positive_signals"], 2,
        )
        surface_evidence = analysis.objects["white_surface_01"].motion_evidence
        self.assertTrue(surface_evidence["raw_moving"])
        self.assertFalse(surface_evidence["selection_moving"])
        self.assertTrue(surface_evidence["structural_motion_suppressed"])
        self.assertGreater(surface_evidence["robot_occlusion_frames"], 0)
        self.assertEqual(
            analysis.objects["white_surface_01"].motion_state, "static",
        )
        occluded_states = [
            state
            for state in analysis.objects["white_surface_01"].temporal_states
            if state["robot_occluded"]
        ]
        self.assertTrue(occluded_states)
        self.assertTrue(all(
            state["visibility_state"] == "partially_occluded"
            for state in occluded_states
        ))
        self.assertTrue(all(
            state["non_graph_occluders"] == ["robot_manipulator"]
            for state in occluded_states
        ))

    def test_shape_change_visible_only_under_robot_occlusion_is_rejected(self):
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(8)]
        base = _mask(12, 24, 20, 28)
        apparent_change = _mask(12, 34, 18, 30)
        towel_masks = [
            apparent_change if frame_idx in (3, 4) else base
            for frame_idx in range(len(frames))
        ]
        robot_masks = [
            apparent_change if frame_idx in (3, 4) else None
            for frame_idx in range(len(frames))
        ]
        towel = _instance("white_towel_01", "white towel", towel_masks)
        analysis = build_temporal_scene_analysis(
            images=frames,
            instances=[towel],
            cotracker_client=_StationaryClient(),
            dataset_name="bridge",
            task_instruction="fold the white towel",
            requested_manipulated_object="white towel",
            eef_masks=robot_masks,
        )
        motion = analysis.objects["white_towel_01"].motion_evidence
        self.assertFalse(motion["raw_deforming"])
        self.assertEqual(motion["mask_area_change_ratio"], 0.0)
        self.assertEqual(motion["mask_aspect_change_ratio"], 0.0)
        self.assertEqual(motion["robot_shape_excluded_frames"], 2)

    def test_image_graph_and_structural_graph_are_never_empty(self):
        first = _instance("cup_01", "cup", [_mask(4, 14)] * 4)
        second = _instance("bowl_01", "bowl", [_mask(38, 50)] * 4, display_index=2)
        instances = [first, second]
        analysis = build_temporal_scene_analysis(
            images=self.frames,
            instances=instances,
            cotracker_client=None,
            dataset_name="bridge",
        )
        graph = build_image_space_scene_graph(
            instances=instances,
            temporal_analysis=analysis,
            image_shape=(64, 64),
            n_frames=4,
            fallback_reasons=["calibration_unavailable"],
        )
        self.assertEqual(graph["graph_mode"], "image_2d")
        self.assertFalse(graph["success"])
        self.assertEqual(len(graph["instances"]), 2)
        self.assertTrue(graph["static_edges"])
        self.assertTrue(graph["static_edges"][0]["relations"])
        self.assertEqual(validate_scene_graph_v3(graph, 4), [])
        strict_violations = validate_scene_graph_v3(
            graph, 4, require_metric=True,
        )
        self.assertIn("annotation_unsuccessful", strict_violations)
        self.assertIn("metric_graph_required", strict_violations)

        graph["manipulated_objects"] = ["red_block_01", "blue_bowl_01"]
        self.assertIn(
            "manipulated_object_budget_exceeded",
            validate_scene_graph_v3(graph, 4),
        )
        graph["motion_policy"]["dataset"] = "fractal"
        self.assertEqual(validate_scene_graph_v3(graph, 4), [])

        structural = structural_fallback_scene_graph(
            n_frames=4, reasons=["no_object_instances"],
        )
        self.assertEqual(structural["instances"][0]["instance_id"], "scene_root")
        self.assertEqual(validate_scene_graph_v3(structural, 4), [])

        rejection = metric_scene_graph_rejection(
            n_frames=4,
            reasons=["calibration_unavailable"],
            instances=instances,
            failure_stage="calibration",
        )
        self.assertFalse(rejection["success"])
        self.assertFalse(rejection["calibration"]["success"])
        self.assertEqual(
            rejection["annotation_status"]["failure_code"],
            "calibration_failed",
        )
        self.assertEqual(rejection["static_edges"], [])
        self.assertEqual(rejection["dynamic_edges"], [])
        self.assertEqual(validate_scene_graph_v3(rejection, 4), [])
        self.assertIn(
            "annotation_unsuccessful",
            validate_scene_graph_v3(rejection, 4, require_metric=True),
        )
        self.assertEqual(
            validate_scene_graph_v3(
                rejection,
                4,
                require_metric=True,
                allow_rejection=True,
            ),
            [],
        )
        recovery_rejection = metric_scene_graph_rejection(
            n_frames=4,
            reasons=["manipulated_object_unknown"],
            instances=instances,
            failure_stage="metric_scene_graph",
            motion_policy={"dataset": "bridge"},
            recovery_diagnostics={
                "attempted": True,
                "accepted": False,
                "failure_code": "target_sparse",
            },
        )
        self.assertEqual(
            recovery_rejection["annotation_status"]["failure_code"],
            "target_sparse",
        )
        self.assertTrue(
            recovery_rejection["motion_policy"][
                "manipulated_object_recovery"
            ]["attempted"]
        )
        self.assertEqual(
            recovery_rejection["metadata"][
                "manipulated_object_recovery"
            ]["failure_code"],
            "target_sparse",
        )
        verified_target_metric_rejection = metric_scene_graph_rejection(
            n_frames=4,
            reasons=["calibration_unavailable"],
            instances=instances,
            failure_stage="calibration",
            motion_policy={
                "dataset": "bridge",
                "manipulated_object_validation": {
                    "version": "target_evidence_v1",
                    "status": "verified",
                    "requested_label": "red block",
                    "selected_instance_id": "red_block_01",
                    "selected_instance_ids": ["red_block_01"],
                    "negative_flags": [],
                },
            },
        )
        self.assertFalse(verified_target_metric_rejection["success"])
        self.assertEqual(
            verified_target_metric_rejection[
                "manipulated_object_validation"
            ]["status"],
            "verified",
        )
        self.assertEqual(
            verified_target_metric_rejection["motion_policy"][
                "manipulated_object_validation"
            ]["status"],
            "verified",
        )
        rejection["static_edges"] = [{
            "valid": True,
            "center_distance_normalized": 0.2,
            "confidence": 0.5,
        }]
        rejection_violations = validate_scene_graph_v3(
            rejection,
            4,
            require_metric=True,
            allow_rejection=True,
        )
        self.assertIn("image_space_relation_present", rejection_violations)
        self.assertIn("rejected_graph_has_relations", rejection_violations)

        graph_failure = metric_scene_graph_rejection(
            n_frames=4,
            reasons=["metric_graph_failed:ValueError"],
            instances=instances,
            failure_stage="metric_scene_graph",
            calibration_status="ok",
            calibration_confidence=1.0,
        )
        self.assertFalse(graph_failure["success"])
        self.assertTrue(graph_failure["calibration"]["success"])
        self.assertEqual(
            graph_failure["annotation_status"]["failure_code"],
            "metric_graph_incomplete",
        )
        recovered_target_geometry_failure = metric_scene_graph_rejection(
            n_frames=4,
            reasons=[
                "manipulated_geometry_incomplete:black_pellets_01:valid=2/4",
                "dynamic_metric_relation_incomplete:black_pellets_01->countertop_01",
            ],
            instances=instances,
            failure_stage="metric_scene_graph",
            calibration_status="ok",
            calibration_confidence=1.0,
            recovery_diagnostics={
                "attempted": True,
                "accepted": True,
                "requested_label": "black pellets",
            },
        )
        self.assertEqual(
            recovered_target_geometry_failure["annotation_status"]["failure_code"],
            "metric_graph_incomplete",
        )
        missing_reference_failure = metric_scene_graph_rejection(
            n_frames=4,
            reasons=[
                "required_instruction_reference_missing:tall_wooden_cylinder",
            ],
            instances=instances,
            failure_stage="metric_scene_graph",
            calibration_status="ok",
            calibration_confidence=1.0,
        )
        self.assertEqual(
            missing_reference_failure["annotation_status"]["failure_code"],
            "instruction_reference_missing",
        )
        self.assertEqual(
            validate_scene_graph_v3(
                graph_failure,
                4,
                require_metric=True,
                allow_rejection=True,
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
