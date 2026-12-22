import numpy as np
from types import SimpleNamespace

from annotator.pipeline.calibration.eef_tracker import EEFTracker


def _pair_stats(*, joint, in_mask, flip, distance, pairs=8):
    return SimpleNamespace(
        joint_visibility_ratio=joint,
        in_mask_ratio=in_mask,
        order_flip_ratio=flip,
        distance_cv=distance,
        valid_pair_mask=np.ones(pairs, dtype=bool),
    )


def test_near_threshold_dual_pair_degrades_instead_of_falling_to_cluster():
    stats = _pair_stats(
        joint=0.65, in_mask=0.44, flip=0.14, distance=0.06,
    )

    assert EEFTracker._dual_anchor_quality_tier(stats) == "degraded"


def test_incoherent_dual_pair_is_still_rejected():
    stats = _pair_stats(
        joint=0.65, in_mask=0.44, flip=0.35, distance=0.06,
    )

    assert EEFTracker._dual_anchor_quality_tier(stats) == "reject"


def _square_mask(center_x, center_y, size=15, shape=(128, 128)):
    mask = np.zeros(shape, dtype=bool)
    radius = size // 2
    mask[
        center_y - radius:center_y + radius + 1,
        center_x - radius:center_x + radius + 1,
    ] = True
    return mask


def test_border_attached_mask_uses_distal_interior_keypoint():
    mask = np.zeros((128, 128), dtype=bool)
    # A thick wrist enters at the top and narrows toward the gripper.
    mask[:42, 48:80] = True
    mask[38:94, 56:72] = True

    point = EEFTracker.extract_stable_keypoint(None, mask)

    assert point is not None
    assert 56 <= point[0] <= 71
    assert point[1] >= 68
    assert mask[int(round(point[1])), int(round(point[0]))]


def test_border_attached_mask_keeps_entry_identity_after_side_contact():
    mask = np.zeros((128, 128), dtype=bool)
    # The top-entering arm later brushes the left border.  Top remains the
    # dominant entry edge, but not by the old 2x margin.
    mask[:44, :50] = True
    mask[:118, 38:66] = True

    point = EEFTracker.extract_stable_keypoint(None, mask)

    assert point is not None
    assert point[1] >= 86
    assert mask[int(round(point[1])), int(round(point[0]))]


def test_non_border_mask_keeps_distance_transform_incenter():
    mask = _square_mask(64, 52, size=21)

    point = EEFTracker.extract_stable_keypoint(None, mask)

    assert point is not None
    assert np.linalg.norm(np.asarray(point) - np.asarray([64, 52])) <= 1.5


def test_distal_policy_recovers_arm_entry_direction_after_propagation_gap():
    mask = np.zeros((128, 128), dtype=bool)
    # Google Robot enters from the right.  SAM propagation misses the last six
    # image columns, so the ordinary border-contact rule cannot infer entry.
    # A thick proximal link would otherwise win the distance transform.
    mask[42:86, 86:122] = True
    mask[54:74, 28:96] = True

    ordinary = EEFTracker.extract_stable_keypoint(None, mask)
    distal = EEFTracker.extract_stable_keypoint(
        None, mask, prefer_distal=True,
    )

    assert ordinary is not None and distal is not None
    assert ordinary[0] >= 85
    assert distal[0] <= 50
    assert mask[int(round(distal[1])), int(round(distal[0]))]


def test_mask_anchor_fusion_recovers_flow_invisible_frames():
    n_frames = 8
    raw = np.asarray([[40 + 3 * index, 64] for index in range(n_frames)])
    tracked = raw.astype(np.float32)
    tracked_visibility = np.asarray(
        [True, True, False, False, True, False, True, True], dtype=bool,
    )
    masks = [_square_mask(int(point[0]), int(point[1])) for point in raw]

    points, visibility, sources = EEFTracker.fuse_mask_anchor_observations(
        tracked,
        tracked_visibility,
        raw,
        masks,
        np.full(n_frames, 0.8),
        (128, 128),
    )

    assert visibility.all()
    assert np.allclose(points, raw)
    assert list(sources).count("mask_anchor") == 3
    assert list(sources).count("cotracker") == 5


def test_mask_anchor_fusion_does_not_mix_wrist_and_distal_anchor_tracks():
    n_frames = 12
    raw = np.asarray([
        [44 + 2 * index, 72 + index] for index in range(n_frames)
    ], dtype=float)
    tracked = raw.copy()
    tracked[:5, 1] -= 20.0
    tracked_visibility = np.asarray(
        [True] * 5 + [False] * (n_frames - 5), dtype=bool,
    )
    masks = [
        _square_mask(int(point[0]), int(point[1]), size=19)
        for point in raw
    ]

    points, visibility, sources = EEFTracker.fuse_mask_anchor_observations(
        tracked,
        tracked_visibility,
        raw,
        masks,
        np.full(n_frames, 0.9),
        (128, 128),
    )

    assert visibility.all()
    assert np.allclose(points, raw)
    assert set(sources) == {"mask_anchor"}


def test_mask_anchor_fusion_keeps_well_covered_flow_track():
    n_frames = 12
    raw = np.asarray([
        [44 + 2 * index, 72 + index] for index in range(n_frames)
    ], dtype=float)
    tracked = raw.copy()
    tracked[:, 1] -= 20.0
    tracked_visibility = np.asarray(
        [True] * 10 + [False] * 2, dtype=bool,
    )
    masks = [
        _square_mask(int(point[0]), int(point[1]), size=19)
        for point in raw
    ]

    points, visibility, sources = EEFTracker.fuse_mask_anchor_observations(
        tracked,
        tracked_visibility,
        raw,
        masks,
        np.full(n_frames, 0.9),
        (128, 128),
    )

    assert visibility.all()
    assert np.allclose(points[:10], tracked[:10])
    assert list(sources).count("cotracker") == 10
    assert list(sources).count("mask_anchor") == 2


def test_mask_anchor_fusion_rejects_edge_low_confidence_and_isolated_jump():
    raw = np.asarray([
        [50, 60], [53, 60], [110, 20], [59, 60], [5, 60], [65, 60],
    ], dtype=float)
    masks = [_square_mask(int(point[0]), int(point[1])) for point in raw]
    confidences = np.asarray([0.8, 0.8, 0.8, 0.8, 0.8, 0.1])

    _, visibility, sources = EEFTracker.fuse_mask_anchor_observations(
        np.full_like(raw, np.nan),
        np.zeros(len(raw), dtype=bool),
        raw,
        masks,
        confidences,
        (128, 128),
    )

    assert visibility.tolist() == [True, True, False, True, False, False]
    assert sources[2] == "invalid"


def test_mask_anchor_fusion_accepts_sustained_border_entry_growth():
    heights = [4, 7, 12, 18, 26, 38, 52, 66]
    masks = []
    raw = []
    for extent in heights:
        mask = np.zeros((128, 128), dtype=bool)
        mask[:extent, 54:74] = True
        masks.append(mask)
        point = EEFTracker.extract_stable_keypoint(None, mask)
        raw.append(point if point is not None else (np.nan, np.nan))
    raw = np.asarray(raw, dtype=float)

    _, visibility, sources = EEFTracker.fuse_mask_anchor_observations(
        np.full_like(raw, np.nan),
        np.zeros(len(raw), dtype=bool),
        raw,
        masks,
        np.full(len(raw), 0.8),
        (128, 128),
        border=6,
    )

    # Partial top-border slivers may remain unusable, but the sustained full
    # entry must provide enough independent anchors for calibration.
    assert visibility[-5:].all()
    assert list(sources).count("mask_anchor") >= 5


def test_mask_anchor_fusion_rejects_isolated_giant_area_mask():
    masks = [_square_mask(50 + index, 60, size=15) for index in range(7)]
    masks[3] = np.zeros((128, 128), dtype=bool)
    masks[3][20:110, 20:110] = True
    raw = np.asarray([
        EEFTracker.extract_stable_keypoint(None, mask) for mask in masks
    ], dtype=float)

    _, visibility, sources = EEFTracker.fuse_mask_anchor_observations(
        np.full_like(raw, np.nan),
        np.zeros(len(raw), dtype=bool),
        raw,
        masks,
        np.full(len(raw), 0.8),
        (128, 128),
        border=6,
    )

    assert not visibility[3]
    assert sources[3] == "invalid"


def test_sparse_candidate_flow_rejects_static_false_positive():
    class _FlowClient:
        def track(self, *, video, queries, **_kwargs):
            n_frames = len(video)
            tracks = np.zeros((n_frames, len(queries), 2), dtype=np.float32)
            for query_idx, query in enumerate(queries):
                if query[2] < 20.0:
                    tracks[:, query_idx] = [10.0, 10.0]
                else:
                    tracks[:, query_idx, 0] = 20.0 + 2.5 * np.arange(
                        n_frames
                    )
                    tracks[:, query_idx, 1] = 30.0
            return tracks, np.ones((n_frames, len(queries)), dtype=bool)

    tracker = EEFTracker(
        SimpleNamespace(), None, _FlowClient(),
    )
    images = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(6)]
    candidate_sets = {}
    for frame_idx in (0, 2, 4):
        static_mask = _square_mask(10, 10, size=9, shape=(64, 64))
        moving_x = 20 + int(2.5 * frame_idx)
        moving_mask = _square_mask(
            moving_x, 30, size=9, shape=(64, 64),
        )
        candidate_sets[frame_idx] = [
            (static_mask, 0.95, np.asarray([10.0, 10.0])),
            (moving_mask, 0.60, np.asarray([moving_x, 30.0])),
        ]
    eef_positions = np.column_stack([
        0.01 * np.arange(6), np.zeros(6), np.full(6, 0.2),
    ])

    selected = tracker._select_sparse_candidates_by_flow(
        images, candidate_sets, eef_positions,
    )

    assert sorted(selected) == [0, 2, 4]
    for frame_idx, (mask, _score) in selected.items():
        assert mask[30, 20 + int(2.5 * frame_idx)]
        assert not mask[10, 10]
