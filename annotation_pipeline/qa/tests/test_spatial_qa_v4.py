from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pytest

from src import translate as translate_mod
from src.config import Layout
from src.episode import Episode
from src.v4_prompt import (
    CONFLICTING_POLICY_SENTINELS,
    FRACTAL_PROMPT_PATH,
    PRIVATE_NOTE_SENTINELS,
    PROMPT_PATH,
    prompt_path,
    prompt_sha256,
    render_system,
    render_user,
)
from src.v4_rules import (
    RulePlan,
    SELF_MOTION_SUBTYPES,
    _assign_slots,
    _camera_relation_after_turn,
    _numeric_options,
    _operation_candidate_role_exclusions,
    _operation_state_candidate,
    _operation_target_candidates,
    _ordered_camera_turns,
    _pairwise_camera_rotation_fact,
    _relation_signatures,
    _visual_destination_complex_requests,
    _visual_operation_relative_requests,
    _counting_fact,
    build_rule_plan,
    episode_eligibility,
    instruction_rejection_reason,
    metric_fact,
    select_keyframes,
)
from src.v4_run import (
    _model_content,
    _model_input_options,
    _ref_preview,
    _restore_delivery_translations,
    _translation_sidecar_path,
)
from src.v4_sources import (
    EpisodeRef,
    load_source,
    parse_episode_refs,
    resolve_source,
    successful_episode_ids,
)
from src.v4_visual import _numbering, _possible_mask_alias_groups
import src.v4_sources as v4_sources
from src.v4_validate import (
    _action_lemmas,
    _original_binds_relation_to_label,
    _select_delivery,
    reconcile_and_validate as _reconcile_and_validate,
)


ROOT = Path(__file__).resolve().parents[1]
BASE_PROMPT = ROOT / "prompt" / "prompt-0904" / "prompt-0904-clean.json"


def test_episode_refs_accept_batch_file_format_and_comments() -> None:
    refs = parse_episode_refs(
        """
        # forward partition
        bridge:1
        bridge:2, fractal:30
        fractal:31  # reverse partition
        bridge:1   # duplicate is ignored
        """
    )
    assert [ref.key for ref in refs] == [
        "bridge:1", "bridge:2", "fractal:30", "fractal:31"
    ]


def test_large_batch_log_preview_is_bounded() -> None:
    refs = [EpisodeRef("bridge", idx) for idx in range(20)]
    preview = _ref_preview(refs)
    assert "bridge:0" in preview
    assert "bridge:19" in preview
    assert "12 omitted" in preview
    assert "bridge:10" not in preview


def test_v4_translation_collects_labels_from_delivery_schema() -> None:
    record = {
        "visual_manifest": {
            "numbering": [{"label": "metal pot"}, {"label": "red fork"}],
        },
        "unnumbered_objects": [{"label": "purple cloth"}],
        "qa_pairs": [{
            "resolved_labels": ["metal pot"],
            "landmark_labels": ["wood table"],
        }],
        "reserve_pairs": [{"resolved_labels": ["drawer"]}],
        "rejected_pairs": [{"landmark_labels": ["cabinet"]}],
        "refused_pairs": [{"resolved_labels": ["lower cabinet door"]}],
    }
    assert translate_mod._labels([record]) == [
        "cabinet",
        "drawer",
        "lower cabinet door",
        "metal pot",
        "purple cloth",
        "red fork",
        "wood table",
    ]


def test_v4_translation_injects_all_delivery_text_fields() -> None:
    class FakeClient:
        provider = "fake"
        model = "fake-translator"

        def complete_json(self, **_: object) -> dict:
            return {
                "items": [
                    {"id": 1, "zh": "应将物体移向哪个方向？"},
                    {"id": 2, "zh": "A"},
                    {"id": 3, "zh": "末帧显示物体在右侧。"},
                    {"id": 4, "zh": "左"},
                    {"id": 5, "zh": "右"},
                ]
            }

    record = {
        "dataset": "bridge",
        "episode_idx": 7,
        "original_instruction": "move the object",
        "qa_pairs": [{
            "slot_id": "2.1.rel.01",
            "qa_type": "spatial_relative_reference",
            "question_en": "Which direction should the object move?",
            "answer_en": "A",
            "rationale_en": "The final frame shows the object on the right.",
            "options_en": ["left", "right"],
        }],
    }
    stage = translate_mod.translate_record(
        record, {"entries": {}}, FakeClient()
    )
    assert stage["schema"] == "anno0829_translation_v2"
    assert stage["requested"] == 5
    assert stage["missing"] == []
    assert translate_mod.inject(record, stage) == 5
    pair = record["qa_pairs"][0]
    assert pair["question_zh"] == "应将物体移向哪个方向？"
    assert pair["answer_zh"] == "A"
    assert pair["rationale_zh"] == "末帧显示物体在右侧。"
    assert pair["options_zh"] == ["左", "右"]


def test_empty_translation_field_remains_pending() -> None:
    record = {
        "qa_pairs": [{
            "question_en": "Where is the object?",
            "question_zh": "",
            "answer_en": "It is left of the cup.",
            "answer_zh": "它在杯子左侧。",
        }]
    }
    assert translate_mod._pending(record, force=False) == [
        (0, "question", "Where is the object?")
    ]


def test_translation_restores_omitted_v4_frame_prefix() -> None:
    assert translate_mod._restore_frame_prefix(
        "[Frame 0 -> Frame 45] Where did it move?",
        "它移动到了哪里？",
    ) == "[Frame 0 -> Frame 45] 它移动到了哪里？"


def test_v4_translation_sidecars_are_dataset_qualified(tmp_path: Path) -> None:
    layout = Layout(run_tag="test", root=tmp_path)
    path = _translation_sidecar_path(
        layout, {"dataset": "fractal", "episode_idx": 42}
    )
    assert path == (
        tmp_path
        / "pipeline"
        / "translation"
        / "fractal"
        / "episode_000042_translation.json"
    )


def test_revalidation_preserves_translation_only_for_unchanged_english() -> None:
    previous = [{
        "slot_id": "2.1.rel.01",
        "question_en": "Move the object right.",
        "answer_en": "Move the object.",
        "rationale_en": "The motion is rightward.",
        "options_en": ["left", "right"],
        "question_zh": "将物体向右移动。",
        "answer_zh": "移动物体。",
        "rationale_zh": "运动方向向右。",
        "options_zh": ["左", "右"],
    }]
    record = {"qa_pairs": [{
        "slot_id": "2.1.rel.01",
        "question_en": "Move the object to the right.",
        "answer_en": "Move the object.",
        "rationale_en": "The motion is rightward.",
        "options_en": ["left", "right"],
    }]}
    assert _restore_delivery_translations(record, previous) == 4
    pair = record["qa_pairs"][0]
    assert "question_zh" not in pair
    assert pair["answer_zh"] == "移动物体。"
    assert pair["rationale_zh"] == "运动方向向右。"
    assert pair["options_zh"] == ["左", "右"]


def test_action_lemma_check_detects_dropped_second_operation() -> None:
    original = _action_lemmas("move the pot and put it on the purple cloth")
    assert original == {"move", "put"}
    assert original - _action_lemmas("Move the object on the purple cloth.") == {
        "put"
    }
    assert not original - _action_lemmas(
        "Move the object left of the spoon and put it on the purple cloth."
    )


def test_original_destination_relation_is_not_reused_as_target_state() -> None:
    original = "move the pot and put it on the purple cloth"
    assert _original_binds_relation_to_label(original, "on", "purple cloth")
    assert not _original_binds_relation_to_label(
        original, "nearest", "purple cloth"
    )
    assert not _original_binds_relation_to_label(original, "on", "red spoon")


def test_v4_bridge_roots_and_camera_are_independently_relocatable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    annotations = tmp_path / "graph-json"
    masks = tmp_path / "mask-cache"
    videos = tmp_path / "rgb"
    monkeypatch.setattr(v4_sources, "BRIDGE_ANNOTATION_ROOT", annotations)
    monkeypatch.setattr(v4_sources, "BRIDGE_MASK_ROOT", masks)
    monkeypatch.setattr(v4_sources, "BRIDGE_VIDEO_ROOT", videos)
    monkeypatch.setattr(v4_sources, "BRIDGE_CAMERA", "portable_camera")

    paths = resolve_source(EpisodeRef("bridge", 1234))
    assert paths.annotation == annotations / "episode_001234_annotation.json"
    assert paths.masks == masks / "episode_001234_hybrid_scene_graph_masks.npz"
    assert paths.rgb_video == (
        videos
        / "chunk-001"
        / "observation.images.portable_camera"
        / "episode_001234.mp4"
    )
    assert paths.camera == "portable_camera"


def reconcile_and_validate(*args, **kwargs):
    """Existing validator unit cases exercise the opt-in strict policy."""
    kwargs.setdefault("strict_validation", True)
    return _reconcile_and_validate(*args, **kwargs)


def test_v4_prompt_removes_legacy_role_and_retains_tuned_parent_material() -> None:
    parent = json.loads(BASE_PROMPT.read_text(encoding="utf-8"))
    parent["order"].remove("role")
    parent["system"].pop("role")
    child = json.loads(PROMPT_PATH.read_text(encoding="utf-8"))
    extension = child.pop("v4_extension")
    # The V4 document already carried the later calibrated slanted-axis wording;
    # this test is about removal of the obsolete image role, not that prior change.
    parent["system"]["direction_frame"] = child["system"]["direction_frame"]
    assert child == parent
    assert extension["inherits"]["source"] == BASE_PROMPT.name
    assert extension["inherits"]["runtime_base_injection"] is False
    assert extension["inherits"]["retained_base_blocks"] == []
    assert extension["inherits"]["retained_operation_relative_categories"] == []
    assert extension["inherits"]["removed_base_blocks"] == ["system.role"]
    assert (
        extension["inherits"]["operation_relative_source"]
        == "prompt-0904-manip_qa.json"
    )
    assert (
        extension["task_families"]["spatial_operation_instruction"]
        ["overall_quota"]["target_average_per_eligible_episode"]
        == 6
    )
    rendered = render_system()
    # Allow the explicit Bridge set/role and rank/frame rules without unbounded
    # prompt growth. All previous semantic invariants remain tested below.
    assert len(rendered) < 23_000
    assert extension["runtime_prompt"]["overview"]
    assert extension["runtime_prompt"]["what_to_annotate"]
    # Evidence hierarchy and endpoint semantics remain explicit after compaction.
    for principle in (
        "F0 BEFORE, floor(L/2) MIDPOINT AUXILIARY, and F(L-1) AFTER",
        "left column is clean RGB and primary evidence",
        "Clear gripper interaction, motion, and endpoint outrank all instruction/action/target priors",
        "correct a clear conflict",
        "Target references use F0",
        "destination/landing references use F(L-1)",
        "same one visually tracked operated physical object",
        "audit once",
        "actual action chain across every accepted non-metric 2.1 slot",
        "never a lookalike, static object, attached part, or new tag row",
        "Never mention a demonstration",
        "SAM fault alone is not a reason to refuse",
        "never infer centimetres or directions from mask pixels",
    ):
        assert principle in rendered
    # Open-world whole-object reasoning includes the Bridge 22582 alias failure mode.
    for principle in (
        "including sure unnumbered ones",
        "generic upstream name stays unresolved",
        "never guess to fill a slot",
        "object/thing/item/shape/piece is allowed only as a deliberate neutral 2.1 head",
        "forbidden as a 2.2 entity name",
        "not identity",
        "count each physical object once",
        "Handles, spoon heads, pulls",
        "Separate parent structure from movable part",
    ):
        assert principle in rendered
    assert "purple spoon" not in rendered.lower()
    assert "purple spoon" not in FRACTAL_PROMPT_PATH.read_text(encoding="utf-8").lower()
    # Core 2.1 semantics and all tuned task families survive in one canonical copy.
    for principle in (
        "C0 >= 2",
        "C1 = 1",
        "use object/thing",
        "without leaking the type",
        "action verb plus neutral head noun",
        "never silently from the answer's leaf class",
        "other action side stay explicit",
        "two simple, two comparison, and two counting requests",
        "no 10 cm cutoff",
        "A referent-landmark pair has one fact per frame",
        "two candidates plus a separate unique landmark",
        "ranked comparison states its complete named set",
        "Compare center-to-center separation",
        "a heterogeneous generic 'objects' set is invalid",
        "from nearest to farthest relative to the robot operating side",
        "physical center-to-center",
        "COMPOSITION explicitly states at least two complete named relations",
    ):
        assert principle in rendered
    # Precedence, camera-view axes, intrinsic fixture fronts, and passive yaw maps remain.
    for principle in (
        "first test in/inside and on/on-top support",
        "UPPER-LEFT to LOWER-RIGHT",
        "LOWER-LEFT to UPPER-RIGHT",
        "25-30 degrees below image horizontal",
        "60-65 degrees above image horizontal",
        "use the camera-view tabletop axes for ordinary objects",
        "large fixed structure with a clearly visible front/opening",
        "Small objects have no own axes",
        "Left/right is always camera-view",
        "when both components are comparable",
        "RIGHT: front->left, left->behind, behind->right, right->front",
        "LEFT: front->right, left->front, behind->left, right->behind",
    ):
        assert principle in rendered
    assert all(sentinel not in rendered for sentinel in PRIVATE_NOTE_SENTINELS)
    assert all(
        sentinel.lower() not in rendered.lower()
        for sentinel in CONFLICTING_POLICY_SENTINELS
    )
    assert re.search(r"[\u3400-\u9fff]", rendered) is None
    schema_keys = list(extension["model_output_schema"]["pairs"][0])
    assert schema_keys == extension["output_contract"]["pair_fields"]
    assert schema_keys == ["task_type", "english_qa", "accepted"]
    section_offsets = [
        rendered.index(heading)
        for heading in (
            "1. OVERVIEW",
            "2. WHAT TO ANNOTATE",
            "3. RETURN FORMAT",
            "4. WHEN TO REJECT",
        )
    ]
    assert section_offsets == sorted(section_offsets)
    assert "COPIED 0904 2.1.1 VISUAL-SELECTION GUIDE" not in rendered
    assert "V4 TASK EXTENSIONS" not in rendered
    for stale_fragment in (
        "Move the spatial content to the destination, or use `region`",
        "`region` on the target is REQUIRED",
        "Moving all the spatial content to the destination is not good enough",
        "Allowed because this is the DESTINATION",
        "Pick up the apple near the left edge of the table",
        "the ANSWER supplies the fuller identification the question withheld",
        "Report it in the reply",
        "say what you counted instead",
        "Its rationale may say",
        "The camera-rotation rationale",
        "Put the mapped relation in transformed_relation",
        "If a category lacks real evidence, return fewer",
        "visual_destination_object_request selects one existing destination among alternatives at the supplied pre-action frame",
    ):
        assert stale_fragment not in rendered
    assert "Return every requested candidate exactly once" in rendered


def test_v4_prompt_restores_open_world_visual_audit_without_restoring_relaxed_modes() -> None:
    child = json.loads(PROMPT_PATH.read_text(encoding="utf-8"))
    extension = child["v4_extension"]
    rendered = render_system()

    assert "object list" in rendered
    assert "including sure unnumbered ones" in rendered
    assert "missing, split, merged, partial, misplaced, spurious, or mislabelled" in rendered
    assert "heterogeneous generic 'objects' set is invalid" in rendered
    assert "action, source, destination, support, and containment" in rendered
    assert "descriptive | locating | region" not in rendered
    assert re.search(r"[\u3400-\u9fff]", rendered) is None

    pair_fields = extension["output_contract"]["pair_fields"]
    assert pair_fields == ["task_type", "english_qa", "accepted"]
    assert not any(field.endswith("_zh") for field in pair_fields)
    assert list(extension["model_output_schema"]) == ["pairs"]
    for obsolete in (
        "object_inventory_complete",
        "action_target_audit",
        "unnumbered_objects",
        "visual_grounding",
        "refused_reason",
        "semantic_checksum",
    ):
        assert obsolete not in rendered


@pytest.mark.parametrize("dataset", ["bridge", "fractal"])
def test_runtime_prompt_keeps_2_1_as_imperative_instruction_rewrite(
    dataset: str,
) -> None:
    rendered = render_system(dataset)
    assert "2.1 SURFACE FIREWALL" in rendered
    assert "one complete prospective IMPERATIVE robot command" in rendered
    assert "never an interrogative, Which/What/Where/Who/How" in rendered
    assert "constraint deferred to the answer" in rendered
    assert "Only 2.2 is interrogative scene QA" in rendered
    assert "COMPLETE 2.1 COMMAND" in rendered


@pytest.mark.parametrize("dataset", ["bridge", "fractal"])
def test_runtime_prompt_preserves_explicit_relation_origins_and_complex_premises(
    dataset: str,
) -> None:
    rendered = render_system(dataset)
    for principle in (
        "Every binary relation names both entities",
        "the pot is in front of the microwave",
        "front-right burner",
        "A supplied viewpoint slot instead defines temporary axes",
        "VIEWPOINT explicitly states where the observer stands and what they face",
        "COMPOSITION explicitly states at least two complete named relations",
        "CAMERA literally states 'After the camera turns LEFT/RIGHT by 90 degrees'",
        "Hide only derivation--never premise, hypothesis, required entity, candidate set, or turn",
        "Target facts use F0; goal facts use F(L-1)",
        "a true F0 source phrase may itself pass C0/C1",
        "Never reuse a destination relation",
        "keep every RGB-audited action step explicit",
        "before refusing a flexible slot inspect every allowed side",
        "if the referent is first, say first",
        "non-first ordinal is only a diversity tie-breaker",
        "changing on to from or rewording that same support fact",
        "Identify each entity without stating the very relation being asked",
        "Use uncertainty intervals only to audit overlap/precision",
        "never print one unless explicitly requested",
        "temporal union, not a simultaneous inventory",
        "no third landmark is required",
        "correct A/B/C/D letters are approximately equally likely",
        "never 'the image', 'picture', 'photograph', or 'storyboard'",
    ):
        assert principle in rendered


BASE_COUNTING_MEMBERSHIP = (
    "Build membership from clean RGB, include sure unnumbered members, "
    "and count each whole physical object once."
)
BRIDGE_COUNTING_RGB_RECOVERY = (
    "Build the named set by surveying whole independent objects in the bound LEFT RGB panel "
    "before consulting the numbered list. An independently visible object remains a member "
    "when it has no tag or SAM merges it into a table, counter, background, or larger-object "
    "mask; do not inherit that mask's class or erase the object. Inspect the RGB regions "
    "covered by these broad masks for such omitted members. Count the RGB object once, not "
    "its mask regions; an attached handle or coloured part is not another object. A member "
    "recovered this way needs no 3D entry for non-metric counting and gains no invented metric value."
)


@pytest.mark.parametrize("dataset", ["bridge", "fractal"])
def test_rgb_surface_recovery_is_enabled_in_bridge_runtime_only(dataset: str) -> None:
    # This is a prompt-routing regression, not a semantic output validator.
    rendered = render_system(dataset)
    assert rendered.count(BRIDGE_COUNTING_RGB_RECOVERY) == (1 if dataset == "bridge" else 0)
    assert rendered.count(BASE_COUNTING_MEMBERSHIP) == (0 if dataset == "bridge" else 1)


@pytest.mark.parametrize("dataset", ["bridge", "fractal"])
def test_tables_are_excluded_from_intrinsic_fixture_facing_in_runtime(dataset: str) -> None:
    # Check the actual model prompt, without adding a QA output validator.
    rendered = render_system(dataset)
    assert "Tables/tabletops are not an exception: use the camera-view axes." in rendered
    assert "such as a table, microwave" not in rendered
    assert "such as a microwave, cabinet, drawer, oven, or refrigerator: there use its facing." in rendered
    assert "FRONT means view-far, away from the camera; BEHIND means view-near, toward the camera." in rendered


@pytest.mark.parametrize("dataset", ["bridge", "fractal"])
def test_table_end_wording_preserves_existing_depth_counting_anchor(dataset: str) -> None:
    rendered = render_system(dataset)
    assert "'at the near end of the table' and 'at the far end of the table'" in rendered
    assert "near is view-near and far is view-far" in rendered
    assert "from nearest to farthest relative to the robot operating side" in rendered
    assert "from farthest to nearest relative to that side" in rendered
    assert "C0 >= 2" in rendered and "C1 = 1" in rendered


def test_v4_dataset_prompts_only_differ_in_axes_and_bridge_counting_policy() -> None:
    bridge_doc = json.loads(PROMPT_PATH.read_text(encoding="utf-8"))
    fractal_doc = json.loads(FRACTAL_PROMPT_PATH.read_text(encoding="utf-8"))
    bridge = render_system("bridge")
    fractal = render_system("fractal")

    assert prompt_path("bridge") == PROMPT_PATH
    assert prompt_path("fractal") == FRACTAL_PROMPT_PATH
    assert prompt_sha256("bridge") != prompt_sha256("fractal")
    assert "BRIDGE CAMERA AXES" in bridge
    assert "the tabletop is oblique" in bridge
    assert "UPPER-LEFT to LOWER-RIGHT" in bridge
    assert "LOWER-LEFT to UPPER-RIGHT" in bridge
    assert "25-30 degrees below image horizontal" in bridge
    assert "60-65 degrees above image horizontal" in bridge
    assert "Do not use raw pixel horizontal/vertical" in bridge
    assert "FRACTAL CAMERA AXES" in fractal
    assert "Image left/right gives view-left/right" in fractal
    assert "image bottom/top gives view-near/view-far" in fractal
    assert "oblique perspective" not in fractal
    assert "oblique projection" not in fractal
    for rendered in (bridge, fractal):
        assert "use the camera-view tabletop axes for ordinary objects" in rendered
        assert "microwave, cabinet, drawer, oven, or refrigerator" in rendered
        assert "Left/right is always camera-view" in rendered
        assert "never rotates a microwave/cabinet/drawer's intrinsic front" in rendered
    assert "both axes are slanted" not in fractal
    assert "UPPER-LEFT to LOWER-RIGHT" not in fractal
    assert "LOWER-LEFT to UPPER-RIGHT" not in fractal
    assert "25-30 degrees below image horizontal" not in fractal
    assert "60-65 degrees above image horizontal" not in fractal

    # Only camera geometry and the explicitly tested Bridge counting/role blocks
    # may differ. Distance, complex tasks, uniqueness, schema and refusals stay shared.
    bridge_doc["system"]["direction_frame"] = fractal_doc["system"]["direction_frame"]
    bridge_rules = bridge_doc["v4_extension"]["system_override"]
    fractal_rules = fractal_doc["v4_extension"]["system_override"]
    bridge_direction_index = next(
        index for index, rule in enumerate(bridge_rules)
        if rule.startswith("TABLETOP DIRECTION CONVENTION")
    )
    fractal_direction_index = next(
        index for index, rule in enumerate(fractal_rules)
        if rule.startswith("FRONT-FACING CAMERA DIRECTION CONVENTION")
    )
    assert bridge_direction_index == fractal_direction_index
    bridge_rules[bridge_direction_index] = fractal_rules[fractal_direction_index]
    bridge_runtime = bridge_doc["v4_extension"]["runtime_prompt"]["what_to_annotate"]
    fractal_runtime = fractal_doc["v4_extension"]["runtime_prompt"]["what_to_annotate"]
    bridge_runtime_index = next(
        index for index, rule in enumerate(bridge_runtime)
        if rule.startswith("BRIDGE CAMERA AXES")
    )
    fractal_runtime_index = next(
        index for index, rule in enumerate(fractal_runtime)
        if rule.startswith("FRACTAL CAMERA AXES")
    )
    assert bridge_runtime_index == fractal_runtime_index
    bridge_runtime[bridge_runtime_index] = fractal_runtime[fractal_runtime_index]
    bridge_counting_index = next(
        index for index, rule in enumerate(bridge_runtime)
        if rule.startswith("COUNTING:")
    )
    fractal_counting_index = next(
        index for index, rule in enumerate(fractal_runtime)
        if rule.startswith("COUNTING:")
    )
    assert bridge_counting_index == fractal_counting_index
    assert bridge_runtime[bridge_counting_index].count(BRIDGE_COUNTING_RGB_RECOVERY) == 1
    assert "not a silently action-filtered subset" in bridge_runtime[bridge_counting_index]
    assert "ORDINAL GROUNDING:" in bridge_runtime[bridge_counting_index]
    assert "COUNT FRAME LOCK:" in bridge_runtime[bridge_counting_index]
    bridge_runtime[bridge_counting_index] = fractal_runtime[fractal_counting_index]
    action_index = next(i for i, line in enumerate(bridge_runtime) if line.startswith("ACTION ROLES:"))
    action_scope = (
        " These exclusions govern action candidates, not membership in a named "
        "counting set; a member still counts even if it cannot receive the action."
    )
    assert bridge_runtime[action_index].endswith(action_scope)
    bridge_runtime[action_index] = bridge_runtime[action_index][:-len(action_scope)]
    overview = bridge_doc["v4_extension"]["runtime_prompt"]["overview"]
    surface_index = next(i for i, line in enumerate(overview) if line.startswith("2.1 SURFACE FIREWALL:"))
    reordered_example = "GOOD Q='Counting the pots from left to right, move the third pot onto the lower-left burner.'"
    assert reordered_example in overview[surface_index]
    overview[surface_index] = overview[surface_index].replace(
        reordered_example,
        "GOOD Q='Move the third pot from left to right onto the lower-left burner.'",
    )
    assert bridge_doc == fractal_doc


def test_bridge_counting_separates_set_membership_from_action_eligibility() -> None:
    bridge = render_system("bridge")
    assert "For 2.1 include only members eligible for that same action role." not in bridge
    assert "even when that object is the source, destination, support or landmark" in bridge
    assert "preserve strict C0 >= 2 and C1 = 1" in bridge
    assert "never command an ineligible object" in bridge
    assert "keep the stated counting set and every non-spatial qualifier" in bridge
    assert "at least two members of that same set must be action-compatible" in bridge
    assert "Ineligible counted members never contribute to C0" in bridge
    assert "ordinal is a spatial rank, not a position in any name, tag, JSON, or candidate list" in bridge
    assert "referent along that axis; its rank is one plus that number" in bridge
    assert "TOP-LEFT F0 RGB" in bridge and "BOTTOM-LEFT AFTER RGB" in bridge
    assert "MID may resolve identity but never supplies the counted position" in bridge
    assert "tilted tabletop axis to those RGB locations" in bridge
    assert "State the named set and counting direction BEFORE the ordinal" in bridge
    assert "put that complete ordered list before the ordinal too" in bridge
    assert "GOOD Q='Counting the pots from left to right, move the third pot" in bridge
    # No per-episode fix/ground truth is sent to the annotator.
    counting = next(line for line in bridge.splitlines() if line.startswith("COUNTING:"))
    for forbidden in ("11153", "2213", "9922", "tall can", "silver lid", "orange cloth"):
        assert forbidden not in counting


def test_bridge_count_first_reorders_tasks_without_changing_their_facts() -> None:
    candidates = [
        {"slot_id": slot, "subtype": subtype,
         "resolved_instance_ids": ["one"], "landmark_instance_ids": ["two"],
         "metric": {"value_cm": 17, "interval_cm": [14, 20]},
         "frame_refs": {"kind": "single", "frames": [0]}}
        for slot, subtype in [
            ("2.1.rel.01", "visual_simple_relation_request"),
            ("2.1.rel.03", "visual_counting_request"),
            ("2.1.dist.01", "pairwise_metric_reference"),
            ("2.1.rel.06", "visual_counting_alternate_request"),
            ("2.2.rel.03", "visual_scene_counting_request"),
        ]
    ]
    original = copy.deepcopy(candidates)
    def payload(dataset):
        plan = RulePlan(ref=EpisodeRef(dataset, 1), eligibility={}, keyframes=[],
                        candidates=candidates, planning_refusals=[], quotas={}, context={})
        return json.loads(render_user(plan, {}))
    bridge, fractal = payload("bridge"), payload("fractal")
    assert [row["slot_id"] for row in bridge["candidates"]] == [
        "2.1.rel.03", "2.1.rel.06", "2.2.rel.03", "2.1.rel.01", "2.1.dist.01",
    ]
    assert [row["slot_id"] for row in fractal["candidates"]] == [row["slot_id"] for row in original]
    assert {row["slot_id"]: row for row in bridge["candidates"]} == {
        row["slot_id"]: row for row in fractal["candidates"]
    }
    assert bridge["candidate_count"] == fractal["candidate_count"] == len(original)
    assert candidates == original


@pytest.mark.parametrize("dataset", ["bridge", "fractal"])
def test_single_mosaic_transport_preserves_bytes_and_dataset_routing(tmp_path, dataset: str) -> None:
    import base64

    path = tmp_path / "paired_storyboard.jpg"
    original = b"original RGB/SAM mosaic bytes"
    path.write_bytes(original)
    user = '{"candidates": [{"metric": {"value_cm": 17}}]}'
    content = _model_content(dataset, user, [path])
    options = _model_input_options(dataset)
    assert len(content) == 2
    images = [part for part in content if part["type"] == "image_url"]
    assert len(images) == 1
    assert base64.b64decode(images[0]["image_url"]["url"].split(",", 1)[1]) == original
    assert next(part["text"] for part in content if part["type"] == "text") == user
    if dataset == "bridge":
        assert options == {"content_order": "text_then_image", "image_detail": "high"}
        assert content[0]["type"] == "text"
        assert images[0]["image_url"]["detail"] == "high"
    else:
        assert options == {"content_order": "image_then_text", "image_detail": "auto_default"}
        assert content[0]["type"] == "image_url"
        assert "detail" not in images[0]["image_url"]


def test_metric_reference_uses_dominant_camera_view_axis() -> None:
    # bridge:10196: the pot is only 3.89 cm forward but 27.08 cm left of
    # the stove.  The old first-match loop chose ``front`` even though left is
    # visually and geometrically dominant.
    pot = {
        "center_base_m": [0.3392, 0.0198, 0.2297],
        "uncertainty_p95_m": 0.0071,
    }
    stove = {
        "center_base_m": [0.3003, -0.2510, 0.2709],
        "uncertainty_p95_m": 0.0128,
    }

    assert _relation_signatures(pot, stove, dominant_only=True) == [("left",)]

    front_left = {
        "center_base_m": [0.10, 0.08, 0.0],
        "uncertainty_p95_m": 0.005,
    }
    origin = {
        "center_base_m": [0.0, 0.0, 0.0],
        "uncertainty_p95_m": 0.005,
    }
    assert _relation_signatures(
        front_left, origin, dominant_only=True
    ) == [("front", "left")]


def test_bridge_10196_metric_reference_regression() -> None:
    ref = EpisodeRef("bridge", 10196)
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()

    rows = [
        row
        for row in plan.candidates
        if row["subtype"] == "direction_plus_metric_reference"
        and row["landmark_instance_ids"] == ["black_stove_01"]
    ]
    assert rows
    assert all(row["semantic_contract"]["relation_code"] == "left" for row in rows)
    assert all(row["metric"]["value_cm"] == 28 for row in rows)


def test_v4_user_prompt_withholds_sam_geometry_from_visual_judgment() -> None:
    plan = RulePlan(
        ref=EpisodeRef("bridge", 1),
        eligibility={"eligible": True},
        keyframes=[],
        candidates=[{
            "slot_id": "2.2.rel.03",
            "task_family": "spatial_relation_qa",
            "category": "spatial_relative_relation",
            "subtype": "visual_scene_counting_request",
            "confidence": 0.0,
            "frame_refs": {"kind": "single", "frames": [0]},
            "resolved_instance_ids": [],
            "metric": None,
            "evidence": {
                "generation_mode": "model_visual_relative",
                "mask_superset_inventory": [{"instance_id": "spoon_head_01"}],
                "clean_rgb_is_authoritative": True,
                "upstream_operated_target_prior": {
                    "instance_id": "wrong_object_01",
                    "label": "wrong object",
                },
            },
            "semantic_contract": {
                "generation_mode": "model_visual_relative",
                "spatial_judgment_source": "clean_rgb_gpt",
                "requested_subcategory": "1.c_counting",
                "question_goal": "Count whole objects once.",
            },
            "taxonomy": {"section": "2.2"},
            "semantic_checksum": "not-needed-by-model",
        }],
        planning_refusals=[],
        quotas={},
        context={
            "original_instruction": "move the wrong object",
            "action_class": "deformable",
            "operated_target_pre_action_audit": {"instance_id": "wrong_object_01"},
        },
    )
    manifest = {
        "numbering_scope": "identity hints",
        "numbering": [{
            "tag": 1,
            "instance_id": "spoon_head_01",
            "label": "white spoon",
            "role": "visual_only_mask_prior",
            "colour": [1, 2, 3],
        }, {
            "tag": 2,
            "instance_id": "purple_object_01",
            "label": "purple object",
            "role": "static_object",
            "colour": [4, 5, 6],
        }],
        "possible_duplicate_or_nested_mask_groups": [{
            "tags": [1, 2],
            "interpretation": "possible_duplicate_alias_or_nested_masks",
        }],
        "visible_tags_by_frame": {"0": [1]},
        "mask_measurements_by_frame": {
            "0": [{"tag": 1, "centroid_px": [12.0, 34.0], "area_px": 56}]
        },
        "images": {},
        "temporal_roles": {
            "midpoint_auxiliary": {"frame_idx": 5, "auxiliary_only": True}
        },
    }
    payload = json.loads(render_user(plan, manifest))
    assert payload["schema"] == "spatial_qa_v4_model_input_v2"
    assert payload["original_instruction"] == "move the wrong object"
    assert payload["upstream_action_class_prior"] == "deformable"
    assert payload["upstream_metric_target_gate_prior"] == {
        "scope": (
            "metric candidate availability only; never identifies the operated object "
            "for model_visual_relative slots"
        )
    }
    assert "upstream_selected_instance_ids" not in payload
    assert "wrong_object_01" not in json.dumps(payload)
    assert "action_class" not in payload
    assert "operated_target_pre_action_audit" not in payload
    assert payload["temporal_roles"]["midpoint_auxiliary"] == {
        "frame_idx": 5,
        "auxiliary_only": True,
    }
    assert payload["visual_evidence"]["authority"] == "whole_objects_in_clean_rgb"
    assert payload["visual_evidence"]["numbered_masks"] == (
        "imperfect per-frame tag/metric priors; never a closed or simultaneous "
        "physical-object inventory"
    )
    assert "legend rows are the union across attached frames" in payload[
        "visual_evidence"
    ]["temporal_tag_identity"]
    assert "count each physical object once" in payload[
        "visual_evidence"
    ]["temporal_tag_identity"]
    assert payload["visual_evidence"]["action_role_labels"].startswith(
        "intentionally omitted"
    )
    assert payload["visual_evidence"]["numbered_objects"][0] == {
        "tag": 1,
        "instance_id": "spoon_head_01",
        "upstream_label_prior": "white spoon",
    }
    generic = payload["visual_evidence"]["numbered_objects"][1]
    assert generic["upstream_label_prior"] == "purple object"
    assert generic["label_status"] == "generic_unresolved"
    assert "never copy into 2.2" in generic["label_policy"]
    assert "label" not in generic
    assert "role" not in generic
    assert "upstream_role_prior" not in json.dumps(payload)
    assert payload["visual_evidence"][
        "possible_duplicate_or_nested_mask_groups"
    ][0]["tags"] == [1, 2]
    assert "mask_measurements_by_frame" not in payload
    assert "centroid_px" not in json.dumps(payload)
    assert "storyboards" not in payload
    candidate = payload["candidates"][0]
    assert candidate["generation_mode"] == "model_visual_relative"
    assert "confidence" not in candidate
    assert candidate["semantic_contract"] == {
        "requested_subcategory": "1.c_counting",
        "question_goal": "Count whole objects once.",
    }
    assert "evidence" not in candidate
    assert "upstream_operated_target_prior" not in json.dumps(candidate)
    assert "semantic_checksum" not in candidate
    assert "taxonomy" not in candidate


def test_possible_mask_alias_groups_are_advisory_not_automatic_merges() -> None:
    one = np.zeros((10, 10), dtype=bool)
    one[2:8, 2:8] = True
    near_copy = one.copy()
    unrelated = np.zeros((10, 10), dtype=bool)
    unrelated[0:2, 0:2] = True

    class FakeMasks:
        @staticmethod
        def mask(instance_id: str, frame_idx: int):
            del frame_idx
            return {
                "spoon_head_01": one,
                "blue_handle_01": near_copy,
                "plate_01": unrelated,
            }[instance_id]

    entries = [
        {"tag": 1, "instance_id": "spoon_head_01", "label": "white spoon"},
        {"tag": 2, "instance_id": "blue_handle_01", "label": "blue spoon"},
        {"tag": 3, "instance_id": "plate_01", "label": "plate"},
    ]
    groups = _possible_mask_alias_groups(entries, FakeMasks(), [0, 4, 9])
    assert len(groups) == 1
    assert groups[0]["tags"] == [1, 2]
    assert groups[0]["mean_iou"] == 1.0
    assert groups[0]["interpretation"] == (
        "possible_duplicate_alias_or_nested_masks"
    )
    assert "tag-to-region mapping warning" in groups[0]["handling"]
    assert "not proof of one physical object" in groups[0]["handling"]
    assert "including an unnumbered object" in groups[0]["handling"]


def test_bridge_22582_flags_the_duplicate_spoon_masks_when_release_is_mounted() -> None:
    ref = EpisodeRef("bridge", 22582)
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        groups = _possible_mask_alias_groups(
            _numbering(episode, masks),
            masks,
            [row["frame_idx"] for row in select_keyframes(episode)],
        )
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()
    by_instances = {tuple(row["instance_ids"]): row for row in groups}
    duplicate = by_instances[("blue_spoon_01", "white_spoon_01")]
    assert duplicate["strong_overlap_frames"] == [0, 14, 27]
    assert duplicate["mean_iou"] > 0.99
    comparison_goal = next(
        row["semantic_contract"]["question_goal"]
        for row in plan.candidates
        if row["slot_id"] == "2.2.rel.02"
    )
    counting_goal = next(
        row["semantic_contract"]["question_goal"]
        for row in plan.candidates
        if row["slot_id"] == "2.2.rel.03"
    )
    assert "binary comparison has two candidates plus a separate landmark" in (
        comparison_goal
    )
    assert "distinct whole physical objects" in comparison_goal
    assert "Never reclassify a generic or uncertain tag" in comparison_goal
    assert "relative to the robot operating side" in counting_goal
    assert "overlapping tags neither prove one object nor create multiple objects" in counting_goal
    assert "refuse if fewer than two unmistakable members remain" in counting_goal


@pytest.mark.parametrize(
    ("length", "expected"),
    [
        (27, [(0, "pre_action"), (13, "midpoint_auxiliary"), (26, "final")]),
        (32, [(0, "pre_action"), (16, "midpoint_auxiliary"), (31, "final")]),
        (2, [(0, "pre_action"), (1, "midpoint_auxiliary"), (1, "final")]),
        (1, [(0, "pre_action"), (0, "midpoint_auxiliary"), (0, "final")]),
    ],
)
def test_v4_storyboard_uses_zero_midpoint_and_last_frame(
    length: int, expected: list[tuple[int, str]],
) -> None:
    episode = Episode(idx=1, raw={"n_frames": length})
    assert [
        (row["frame_idx"], row["purpose"])
        for row in select_keyframes(episode)
    ] == expected


def _counting_point(instance_id: str, label: str, xyz: list[float]) -> dict:
    return {
        "instance_id": instance_id,
        "label": label,
        "role": "static_object",
        "center_base_m": xyz,
        "uncertainty_p95_m": 0.002,
    }


def test_operation_candidate_roles_keep_landmarks_but_not_target_alternatives() -> None:
    episode = Episode(idx=12570, raw={
        "instruction": "put cup on plate",
        "scene_graph_v3": {
            "manipulated_object_validation": {"action_class": "free_rigid"},
        },
    })
    target = {
        **_counting_point("red_plastic_cup_01", "red plastic cup", [0.2, 0.0, 0.04]),
        "role": "manipulated_object",
        "instruction_role": "operated",
        "required_for_instruction": True,
    }
    points = [
        target,
        _counting_point("blue_plate_01", "blue plate", [0.3, 0.0, 0.02]),
        _counting_point("red_pepper_01", "red pepper", [0.3, 0.1, 0.03]),
        _counting_point("blue_cup_01", "blue cup", [0.2, 0.1, 0.04]),
        _counting_point("black_stovetop_01", "black stovetop", [0.1, 0.0, 0.01]),
    ]
    eligible = {
        point["instance_id"]
        for point in _operation_target_candidates(episode, target, points)
    }
    assert eligible == {
        "red_plastic_cup_01", "red_pepper_01", "blue_cup_01"
    }
    excluded = {
        row["instance_id"]: row["reason"]
        for row in _operation_candidate_role_exclusions(episode, target, points)
    }
    assert excluded["blue_plate_01"] == "explicit_reference_or_container_phrase"
    assert excluded["black_stovetop_01"] == "non_manipulable_scene_structure"


def test_operation_candidate_filter_keeps_ambiguous_multiobject_actions() -> None:
    episode = Episode(idx=7, raw={
        "instruction": "put the cup and spoon in the sink",
        "scene_graph_v3": {
            "manipulated_object_validation": {"action_class": "free_rigid"},
        },
    })
    target = _counting_point("cup_01", "cup", [0.2, 0.0, 0.04])
    points = [
        target,
        _counting_point("spoon_01", "spoon", [0.2, 0.1, 0.04]),
        _counting_point("sink_01", "sink", [0.3, 0.0, 0.02]),
    ]
    eligible = {
        point["instance_id"]
        for point in _operation_target_candidates(episode, target, points)
    }
    assert "spoon_01" in eligible
    assert "sink_01" not in eligible


def test_counting_never_treats_a_mixed_retained_subset_as_all_visible_objects() -> None:
    points = [
        _counting_point("yellow_plastic_potato_01", "yellow plastic potato", [0.20, 0.15, 0.04]),
        _counting_point("metal_pot_01", "metal pot", [0.27, 0.05, 0.04]),
        _counting_point("red_toy_pepper_01", "red toy pepper", [0.29, -0.13, 0.04]),
    ]
    assert _counting_fact(
        points,
        "yellow_plastic_potato_01",
        False,
        containment=set(),
    ) is None


def test_counting_uses_a_reproducible_same_kind_set() -> None:
    points = [
        _counting_point("red_plate_01", "red plate", [0.20, 0.12, 0.04]),
        _counting_point("blue_plate_01", "blue plate", [0.24, -0.08, 0.04]),
        _counting_point("metal_pot_01", "metal pot", [0.30, -0.18, 0.04]),
    ]
    fact = _counting_fact(points, "red_plate_01", False, containment=set())
    assert fact is not None
    assert fact["set_label"] == "plates"
    assert fact["ordered_instance_ids"] == ["red_plate_01", "blue_plate_01"]


def test_language_gate_rejects_known_bridge_gibberish() -> None:
    assert instruction_rejection_reason("bmbfbbfgjjg") is not None
    assert instruction_rejection_reason("pick up the apple") is None
    assert instruction_rejection_reason("end effector reaching pot or pan") is None
    assert instruction_rejection_reason("placing the apple on the plate") is None
    assert instruction_rejection_reason("moving the cup") is None


def _low_geometry_episode(instruction: str = "end effector reaching pot or pan") -> Episode:
    return Episode(idx=10, raw={
        "dataset": "bridge",
        "success": True,
        "instruction": instruction,
        "n_frames": 2,
        "scene_graph_v3": {
            "success": True,
            "annotation_policy": {"retained_instance_ids": ["metal_pot_01"]},
            "manipulated_object_validation": {
                "status": "verified",
                "action_class": "free_rigid",
                "selected_instance_id": "metal_pot_01",
            },
            "instances": [{
                "instance_id": "metal_pot_01",
                "label": "metal pot",
                "role": "manipulated_object",
                "instruction_role": "operated",
                "required_for_instruction": True,
                "relation_eligible": True,
                "center_base": [0.25, 0.02, 0.04],
                "geometry_uncertainty_p95_m": 0.01,
                "confidence": 0.55,
                "temporal_states": [{
                    "frame_idx": 0,
                    "published_visible_mask": True,
                    "visible_fraction": 1.0,
                    "confidence": 0.35,
                    "robot_occlusion_overlap": 0.0,
                    "visibility_state": "visible",
                }],
            }],
            "snapshots": {
                "initial": {"frame_idx": 0},
                "final": {"frame_idx": 1},
            },
        },
    })


def test_language_diagnostic_is_audit_only_for_episode_eligibility() -> None:
    eligibility = episode_eligibility(
        EpisodeRef("bridge", 10), _low_geometry_episode("bmbfbbfgjjg")
    )
    assert eligibility["eligible"] is True
    assert eligibility["reasons"] == []
    assert eligibility["audit_warnings"] == [
        "invalid_instruction:too_few_words"
    ]
    assert eligibility["language_gate_mode"] == "audit_only"


def test_operation_state_requires_visual_identity_match_before_using_prior_geometry() -> None:
    episode = _low_geometry_episode()
    episode.raw["dynamic_3d"] = {
        "gripper_trajectory": {"positions_base": [[0.31, -0.02, 0.09]]}
    }
    episode.raw["metric_calibration"] = {"metric_verified": True}
    target = {
        "instance_id": "metal_pot_01",
        "label": "metal pot",
        "center_base_m": [0.25, 0.02, 0.04],
        "uncertainty_p95_m": 0.01,
        "geometry_confidence": 0.9,
        "geometry_source": "per_frame_obb",
        "visibility": {"confidence": 1.0},
    }

    rows = _operation_state_candidate(episode, target, 0)

    assert len(rows) == 2
    for row in rows:
        assert row["evidence"]["target_is_fallible_upstream_metric_prior"] is True
        contract = row["semantic_contract"]
        assert contract["visual_actual_operated_target_match_required"] is True
        assert contract["target_mismatch_policy"].startswith("accepted=false")
        assert "otherwise refuse this slot" in contract["question_goal"]


@pytest.mark.parametrize("dataset", ["bridge", "fractal"])
def test_runtime_prompt_excludes_retired_self_motion_and_operation_state(
    dataset: str,
) -> None:
    rendered = render_system(dataset)
    assert "BOUND FACTS / RGB DIRECTION REVIEW" in rendered
    assert "must match the RGB-audited operated physical object" in rendered
    for retired in (
        "self-motion",
        "self_motion",
        "operation-state",
        "operation_state",
        "action consequence",
        "instruction resolution",
    ):
        assert retired not in rendered.lower()


def test_low_target_geometry_calls_model_plan_and_reweights_to_visual_qa() -> None:
    class FakeMasks:
        labels = ["metal_pot_01"]

        @staticmethod
        def mask(instance_id: str, frame_idx: int):
            return object() if instance_id == "metal_pot_01" and frame_idx == 0 else None

    plan = build_rule_plan(
        EpisodeRef("bridge", 10), _low_geometry_episode(), FakeMasks()
    )
    assert plan.eligibility["eligible"] is True
    assert plan.quotas["metric_geometry_usable"] is False
    assert plan.context["operated_target_pre_action_audit"] == {
        "instance_id": "metal_pot_01",
        "frame_idx": 0,
        "strict_metric_usable": False,
        "failures": ["object_confidence_below_metric_threshold"],
        "fallback": "advisory_geometry_and_rgb_model_audit",
        "model_call_blocked": False,
    }
    assert plan.candidates
    assert all(row.get("metric") is None for row in plan.candidates)
    operated_evidence = next(
        row["evidence"]["upstream_operated_target_prior"]
        for row in plan.candidates
        if "upstream_operated_target_prior" in row.get("evidence", {})
    )
    assert operated_evidence["source_frame_idx"] == 0
    assert operated_evidence["source_frame_role"] == (
        "first_pre_action_identity_only"
    )
    assert operated_evidence["metric_geometry_intentionally_omitted"] is True
    assert operated_evidence["must_not_determine_destination_relation"] is True
    assert "center_base_m" not in operated_evidence
    assert sum(
        row["task_family"] == "spatial_operation_instruction"
        and row["category"] == "spatial_relative_reference"
        for row in plan.candidates
    ) == 6
    assert sum(
        row["task_family"] == "spatial_relation_qa"
        and row["category"] == "spatial_relative_relation"
        for row in plan.candidates
    ) == 6


def test_metric_uncertainty_uses_larger_bound() -> None:
    a = {"uncertainty_p95_m": 0.01}
    b = {"uncertainty_p95_m": 0.02}
    fact = metric_fact(0.10, a, b, metric_verified=False)
    assert fact["interval_m"] == [0.07, 0.13]
    assert fact["quality"] == "approximate"


def test_camera_turn_preference_is_reproducible_and_not_right_only() -> None:
    first_turns = [
        _ordered_camera_turns(Episode(idx=index, raw={}), "apple_01")[0][0]
        for index in range(512)
    ]
    assert set(first_turns) == {"left", "right"}
    assert abs(first_turns.count("left") - first_turns.count("right")) < 80
    assert _ordered_camera_turns(
        Episode(idx=42, raw={}), "apple_01"
    ) == _ordered_camera_turns(Episode(idx=42, raw={}), "apple_01")


def test_destination_capable_visual_requests_cover_discrete_and_final_locations() -> None:
    class FakeMasks:
        labels = ["apple_01", "spoon_01", "plate_01"]

        @staticmethod
        def mask(instance_id: str, frame_idx: int):
            return object() if instance_id and frame_idx in {0, 9} else None

    episode = Episode(idx=17, raw={
        "instruction": "put the apple on the front-left part of the table",
        "n_frames": 10,
        "scene_graph_v3": {
            "annotation_policy": {
                "retained_instance_ids": ["apple_01", "spoon_01", "plate_01"]
            },
            "manipulated_object_validation": {
                "action_class": "free_rigid",
                "selected_instance_id": "apple_01",
            },
        },
    })
    target = {
        **_counting_point("apple_01", "apple", [0.2, 0.0, 0.04]),
        "visibility": {"confidence": 0.95},
        "geometry_confidence": 0.9,
        "geometry_source": "snapshot",
    }

    relative = _visual_operation_relative_requests(
        episode, FakeMasks(), target, 0, 9
    )
    assert len(relative) == 6
    subcategories = [
        row["semantic_contract"]["requested_subcategory"] for row in relative
    ]
    assert subcategories.count("1.a_relation_simple") == 2
    assert subcategories.count("1.b_comparison") == 2
    assert subcategories.count("1.c_counting") == 2
    assert all(row["frame_refs"] == {"kind": "pair", "frames": [0, 9]}
               for row in relative)
    assert all(row["resolved_instance_ids"] == [] for row in relative)
    assert all(
        row["semantic_contract"]["visual_target_correction_allowed"] is True
        for row in relative
    )
    assert all(
        row["semantic_contract"]["metric_target_substitution_forbidden"] is True
        for row in relative
    )
    assert all(
        row["evidence"]["upstream_operated_target_prior"]["instance_id"]
        == "apple_01"
        for row in relative
    )
    assert all(
        "center_base_m" not in row["evidence"]["upstream_operated_target_prior"]
        for row in relative
    )
    assert all(
        row["semantic_contract"]["destination_relation_source"]
        == "last_post_action_clean_rgb_only"
        for row in relative
    )
    assert all(
        row["semantic_contract"]["reference_frame_by_side"] == {
            "operated_object": 0,
            "destination": 9,
            "destination_location": 9,
        }
        for row in relative
    )
    for row in relative:
        sides = row["semantic_contract"]["allowed_reference_sides"]
        assert "operated_object" in sides
        assert "destination" in sides
    simple = [
        row for row in relative
        if row["semantic_contract"]["requested_subcategory"]
        == "1.a_relation_simple"
    ]
    assert all(
        "destination_location" in row["semantic_contract"]["allowed_reference_sides"]
        for row in simple
    )
    primary_simple = next(
        row for row in simple
        if row["semantic_contract"]["simple_priority"] == "primary"
    )
    alternate_simple = next(
        row for row in simple
        if row["semantic_contract"]["simple_priority"]
        == "secondary_different_landmark"
    )
    assert primary_simple["semantic_contract"][
        "same_referent_landmark_pair_single_relation"
    ] is True
    assert primary_simple["semantic_contract"]["preferred_reference_side"] == (
        "operated_object"
    )
    assert primary_simple["semantic_contract"][
        "preferred_reference_side_required_when_supported"
    ] is True
    assert primary_simple["semantic_contract"]["local_adjacency_modifier_allowed"] == [
        "directly", "immediately"
    ]
    assert primary_simple["semantic_contract"]["whole_physical_objects_required"] is True
    assert primary_simple["semantic_contract"][
        "attached_parts_forbidden_as_candidates_or_landmarks"
    ] is True
    assert alternate_simple["semantic_contract"][
        "different_object_landmark_when_both_object_relative_required"
    ] is True
    assert alternate_simple["semantic_contract"][
        "distinct_verified_goal_region_allowed"
    ] is True
    assert alternate_simple["semantic_contract"]["preferred_reference_side"] == (
        "destination_location"
    )
    assert alternate_simple["semantic_contract"][
        "reuse_original_destination_relation_only_when_final_rgb_confirms"
    ] is True
    assert alternate_simple["semantic_contract"][
        "destination_location_fallback_required_before_refusal"
    ] is True
    assert alternate_simple["semantic_contract"][
        "original_destination_landmark_allowed_for_goal_specification"
    ] is True
    assert all(
        row["semantic_contract"][
            "sam_fault_alone_cannot_refuse_nonmetric_visual_slot"
        ] is True
        for row in relative
    )
    assert "no 10 cm cutoff" in primary_simple["semantic_contract"][
        "instruction_goal"
    ]
    assert "changing 'on' to 'from'" in primary_simple["semantic_contract"][
        "instruction_goal"
    ]
    assert "same on/from/support fact" in alternate_simple["semantic_contract"][
        "instruction_goal"
    ]
    assert all(
        "destination_location" not in row["semantic_contract"]["allowed_reference_sides"]
        for row in relative if row not in simple
    )

    complex_rows = _visual_destination_complex_requests(
        episode, FakeMasks(), target, 0, 9
    )
    assert len(complex_rows) == 1
    complex_row = complex_rows[0]
    assert complex_row["frame_refs"]["frames"] == [9]
    assert complex_row["resolved_instance_ids"] == []
    assert complex_row["semantic_contract"]["visual_target_correction_allowed"] is True
    assert "center_base_m" not in complex_row["evidence"][
        "upstream_operated_target_prior"
    ]
    assert complex_row["semantic_contract"]["destination_relation_source"] == (
        "last_post_action_clean_rgb_only"
    )
    assert complex_row["semantic_contract"][
        "cross_slot_destination_baseline_policy"
    ] == "reuse_the_same_current_relation_for_the_same_final_endpoint_and_landmark"
    assert complex_row["semantic_contract"]["requested_subcategory"] == (
        "camera_rotation"
    )
    assert complex_row["semantic_contract"]["allowed_reference_sides"] == [
        "destination_location"
    ]
    assert complex_row["semantic_contract"]["reference_frame_by_side"] == {
        "destination_location": 9,
    }
    assert complex_row["semantic_contract"]["camera_turn"] in {"left", "right"}
    assert complex_row["semantic_contract"][
        "directional_identifiers_require_explicit_frame"
    ] is True
    assert complex_row["semantic_contract"][
        "camera_turn_premise_must_appear_in_question"
    ] is True
    assert complex_row["semantic_contract"][
        "relative_relation_must_name_landmark"
    ] is True
    complex_goal = complex_row["semantic_contract"]["instruction_goal"]
    assert "MUST literally begin with 'After the camera turns" in complex_goal
    assert "explicitly named landmark" in complex_goal
    assert "front-right burner" in complex_goal
    assert complex_row["semantic_contract"]["original_destination_landmark_allowed"] is True
    assert complex_row["semantic_contract"][
        "visually_audited_destination_identity_and_structural_semantics_required"
    ] is True
    assert complex_row["semantic_contract"][
        "original_planar_relation_requires_final_rgb_confirmation"
    ] is True
    assert complex_row["semantic_contract"][
        "sam_fault_alone_cannot_refuse_nonmetric_visual_slot"
    ] is True


def test_noisy_instruction_does_not_hide_visual_destination_evidence() -> None:
    class FakeMasks:
        labels = ["metal_bowl_01", "yellow_sponge_01"]

        @staticmethod
        def mask(instance_id: str, frame_idx: int):
            return object() if instance_id and frame_idx in {0, 9} else None

    # This mirrors Bridge 22582: the language/upstream action class says deformable,
    # while the RGB sequence clearly shows a rigid bowl placement.
    episode = Episode(idx=22582, raw={
        "instruction": "move the towel to lower right corner",
        "n_frames": 10,
        "scene_graph_v3": {
            "annotation_policy": {
                "retained_instance_ids": ["metal_bowl_01", "yellow_sponge_01"]
            },
            "manipulated_object_validation": {
                "action_class": "deformable",
                "selected_instance_id": "yellow_sponge_01",
            },
        },
    })
    upstream_target = {
        **_counting_point("yellow_sponge_01", "yellow sponge", [0.2, 0.0, 0.04]),
        "visibility": {"confidence": 0.95},
        "geometry_confidence": 0.9,
        "geometry_source": "snapshot",
    }

    relative = _visual_operation_relative_requests(
        episode, FakeMasks(), upstream_target, 0, 9
    )
    assert all(row["frame_refs"] == {"kind": "pair", "frames": [0, 9]}
               for row in relative)
    assert all("destination" in row["semantic_contract"]["allowed_reference_sides"]
               for row in relative)
    assert all(
        row["semantic_contract"][
            "destination_reference_requires_visible_destination_action"
        ] is True
        for row in relative
    )
    assert all(row["semantic_contract"]["actual_action_authority"]
               == "clean_rgb_temporal_manipulation" for row in relative)
    assert all(row["semantic_contract"]["original_instruction_is_prior"] is True
               for row in relative)

    complex_rows = _visual_destination_complex_requests(
        episode, FakeMasks(), upstream_target, 0, 9
    )
    assert len(complex_rows) == 1
    assert complex_rows[0]["evidence"][
        "destination_reference_requires_visible_destination_action"
    ] is True
    assert "otherwise refuse it" in complex_rows[0]["semantic_contract"][
        "instruction_goal"
    ]


@pytest.mark.parametrize(
    ("turn", "current", "expected"),
    [
        ("right", "front", "left"),
        ("right", "left", "behind"),
        ("right", "behind", "right"),
        ("right", "right", "front"),
        ("left", "front", "right"),
        ("left", "left", "front"),
        ("left", "behind", "left"),
        ("left", "right", "behind"),
        ("right", "front-left", "behind-left"),
        ("right", "front-right", "front-left"),
        ("left", "front-left", "front-right"),
        ("left", "behind-right", "behind-left"),
    ],
)
def test_camera_relation_uses_one_exact_quarter_turn_mapping(
    turn: str, current: str, expected: str
) -> None:
    assert _camera_relation_after_turn(current, turn) == expected


def test_numeric_options_balance_answer_letter_and_sorted_value_rank() -> None:
    metric = {"value_cm": 40, "interval_cm": [38, 42]}
    letters: set[str] = set()
    numeric_ranks: set[int] = set()
    letter_rank_pairs: set[tuple[str, int]] = set()
    letter_counts = {letter: 0 for letter in "ABCD"}
    rank_counts = {rank: 0 for rank in range(1, 5)}

    for index in range(4096):
        options, correct = _numeric_options(metric, f"numeric-balance-{index}")
        values = [int(str(option["semantic"])[:-2]) for option in options]
        correct_index = ord(correct) - ord("A")
        assert values[correct_index] == 40
        assert len(set(values)) == 4
        assert min(values) > 0

        rank = sorted(values).index(40) + 1
        letters.add(correct)
        numeric_ranks.add(rank)
        letter_rank_pairs.add((correct, rank))
        letter_counts[correct] += 1
        rank_counts[rank] += 1

    assert letters == set("ABCD")
    assert numeric_ranks == {1, 2, 3, 4}
    assert letter_rank_pairs == {
        (letter, rank) for letter in "ABCD" for rank in range(1, 5)
    }
    # Stable hashing should be approximately uniform at corpus scale, not merely
    # produce one token example outside the old always-second shortcut.
    assert all(800 <= count <= 1250 for count in letter_counts.values())
    assert all(800 <= count <= 1250 for count in rank_counts.values())


def test_numeric_options_use_only_feasible_positive_lower_distractors() -> None:
    for value in (1, 2, 6, 12):
        metric = {
            "value_cm": value,
            "interval_cm": [max(0, value - 2), value + 2],
        }
        options, correct = _numeric_options(metric, f"small-distance-{value}")
        values = [int(str(option["semantic"])[:-2]) for option in options]
        assert values[ord(correct) - ord("A")] == value
        assert len(set(values)) == 4
        assert min(values) > 0


def test_pairwise_camera_rotation_uses_stable_preferred_turn() -> None:
    raw = {
        "alignment_3d": {
            "calibration_valid": True,
            "quality_status": "trusted",
            "R_cb": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }
    points = [
        _counting_point("apple_01", "apple", [0.20, 0.10, 0.04]),
        _counting_point("cup_01", "cup", [0.20, -0.10, 0.04]),
    ]
    observed: set[str] = set()
    for index in range(32):
        episode = Episode(idx=index, raw=raw)
        fact = _pairwise_camera_rotation_fact(episode, points, "apple_01")
        assert fact is not None
        expected = _ordered_camera_turns(episode, "apple_01")[0][0]
        assert fact["turn"] == expected
        assert fact["rotation_degrees"] == (90 if expected == "left" else -90)
        observed.add(fact["turn"])
    assert observed == {"left", "right"}


@pytest.mark.parametrize(
    ("ref", "minimum"),
    [
        (EpisodeRef("bridge", 1), 8),
        (EpisodeRef("bridge", 20), 8),
        (EpisodeRef("fractal", 21230), 7),
    ],
)
def test_canary_rule_plans(ref: EpisodeRef, minimum: int) -> None:
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()
    assert plan.eligibility["eligible"] is True
    assert len(plan.keyframes) <= 4
    assert [row["frame_idx"] for row in plan.keyframes] == sorted(
        row["frame_idx"] for row in plan.keyframes
    )
    by_purpose = {row["purpose"]: row["frame_idx"] for row in plan.keyframes}
    if "pre_contact" in by_purpose and "manipulation" in by_purpose:
        assert by_purpose["pre_contact"] < by_purpose["manipulation"]
    assert len(plan.candidates) >= minimum
    assert len({row["slot_id"] for row in plan.candidates}) == len(plan.candidates)
    assert all(len(row["semantic_checksum"]) == 16 for row in plan.candidates)
    assert not any(
        row["category"] == "operation_state"
        or row["subtype"] in SELF_MOTION_SUBTYPES
        for row in plan.candidates
    )
    scene_relative = [
        row for row in plan.candidates
        if row["task_family"] == "spatial_relation_qa"
        and row["category"] == "spatial_relative_relation"
    ]
    assert scene_relative
    assert all(
        (row.get("semantic_contract") or {}).get("generation_mode")
        == "model_visual_relative"
        for row in scene_relative
    )
    if ref == EpisodeRef("fractal", 21230):
        assert any(
            row["task_family"] == "spatial_operation_instruction"
            and row["subtype"] == "destination_direction_plus_metric"
            for row in plan.candidates
        )
        assert not any(
            row["task_family"] == "spatial_operation_instruction"
            and "top_drawer_01" in row["landmark_instance_ids"]
            and row["subtype"] in {"distance_comparison", "direction_plus_metric_reference"}
            for row in plan.candidates
        )


@pytest.mark.parametrize("episode_idx", [3, 5, 9, 10, 19, 21, 455, 457])
def test_reported_bridge_pre_call_false_rejections_now_reach_model_plan(
    episode_idx: int,
) -> None:
    ref = EpisodeRef("bridge", episode_idx)
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()
    assert plan.eligibility["eligible"] is True
    assert plan.candidates
    assert "invalid_instruction:no_supported_action_verb" not in (
        plan.eligibility.get("reasons") or []
    )


def _stub_candidate(family: str, category: str, index: int) -> dict:
    return {
        "slot_id": None,
        "task_family": family,
        "category": category,
        "subtype": f"stub_{index}",
        "resolved_instance_ids": [f"target_{index}"],
    }


def test_operation_request_pool_targets_six_without_padding_and_keeps_reserves() -> None:
    family = "spatial_operation_instruction"
    rel = "spatial_relative_reference"
    dist = "spatial_distance_reference"
    complex_category = "complex_spatial_reasoning"

    pools = {
        (family, rel): [_stub_candidate(family, rel, 0)],
        (family, dist): [_stub_candidate(family, dist, i) for i in range(3)],
        (family, complex_category): [
            _stub_candidate(family, complex_category, i) for i in range(2)
        ],
    }
    candidates, _, quotas = _assign_slots(copy.deepcopy(pools))
    operation = [row for row in candidates if row["task_family"] == family]
    assert len(operation) == 6
    assert quotas[family]["overall"]["padding_used"] is False

    rich = {
        (family, rel): [_stub_candidate(family, rel, i) for i in range(4)],
        (family, dist): [_stub_candidate(family, dist, i) for i in range(3)],
        (family, complex_category): [
            _stub_candidate(family, complex_category, i) for i in range(2)
        ],
    }
    candidates, _, _ = _assign_slots(copy.deepcopy(rich))
    operation = [row for row in candidates if row["task_family"] == family]
    assert len(operation) == 9

    metric_rich = {
        (family, rel): [_stub_candidate(family, rel, i) for i in range(6)],
        (family, dist): [_stub_candidate(family, dist, i) for i in range(5)],
        (family, complex_category): [
            _stub_candidate(family, complex_category, i) for i in range(2)
        ],
    }
    candidates, _, quotas = _assign_slots(copy.deepcopy(metric_rich))
    operation = [row for row in candidates if row["task_family"] == family]
    assert {
        category: sum(row["category"] == category for row in operation)
        for category in (rel, dist, complex_category)
    } == {rel: 6, dist: 5, complex_category: 2}
    assert quotas[family][rel]["request_cap"] == 6
    assert quotas[family][dist]["request_cap"] == 5
    assert quotas[family][complex_category]["request_cap"] == 2

    sparse = {(family, rel): [_stub_candidate(family, rel, 0)]}
    candidates, _, quotas = _assign_slots(copy.deepcopy(sparse))
    operation = [row for row in candidates if row["task_family"] == family]
    assert len(operation) == 1
    assert quotas[family]["overall"]["status"] == "evidence_limited"


def _delivery_rows(
    family: str, category: str, count: int
) -> list[dict]:
    return [
        {
            "slot_id": f"{family}.{category}.{index}",
            "task_family": family,
            "category": category,
            "subtype": f"{category}_{index}",
            "taxonomy": {"subcategory": f"{category}_{index}"},
            "semantic_contract": {},
        }
        for index in range(count)
    ]


def test_delivery_mix_adapts_to_geometry_quality() -> None:
    rows = [
        *_delivery_rows(
            "spatial_operation_instruction", "spatial_relative_reference", 6
        ),
        *_delivery_rows(
            "spatial_operation_instruction", "spatial_distance_reference", 3
        ),
        *_delivery_rows(
            "spatial_operation_instruction", "complex_spatial_reasoning", 2
        ),
        *_delivery_rows("spatial_relation_qa", "spatial_relative_relation", 6),
        *_delivery_rows("spatial_relation_qa", "spatial_distance", 2),
        *_delivery_rows("spatial_relation_qa", "complex_spatial_reasoning", 2),
        *_delivery_rows("spatial_relation_qa", "operation_state", 2),
    ]

    usable, _, _ = _select_delivery(rows)
    usable_counts = {
        (family, category): sum(
            row["task_family"] == family and row["category"] == category
            for row in usable
        )
        for family, category in {
            ("spatial_operation_instruction", "spatial_relative_reference"),
            ("spatial_operation_instruction", "spatial_distance_reference"),
            ("spatial_operation_instruction", "complex_spatial_reasoning"),
            ("spatial_relation_qa", "spatial_relative_relation"),
            ("spatial_relation_qa", "spatial_distance"),
            ("spatial_relation_qa", "complex_spatial_reasoning"),
            ("spatial_relation_qa", "operation_state"),
        }
    }
    assert usable_counts == {
        ("spatial_operation_instruction", "spatial_relative_reference"): 2,
        ("spatial_operation_instruction", "spatial_distance_reference"): 3,
        ("spatial_operation_instruction", "complex_spatial_reasoning"): 1,
        ("spatial_relation_qa", "spatial_relative_relation"): 3,
        ("spatial_relation_qa", "spatial_distance"): 2,
        ("spatial_relation_qa", "complex_spatial_reasoning"): 1,
        ("spatial_relation_qa", "operation_state"): 0,
    }

    scene_distance_seen = 0
    unusable_rows = []
    for row in rows:
        if (
            row["task_family"] == "spatial_operation_instruction"
            and row["category"] == "spatial_distance_reference"
        ) or row["category"] == "operation_state":
            continue
        if row["category"] == "spatial_distance":
            scene_distance_seen += 1
            if scene_distance_seen > 1:
                continue
        unusable_rows.append(row)
    unusable, _, _ = _select_delivery(unusable_rows)
    unusable_counts = {
        (family, category): sum(
            row["task_family"] == family and row["category"] == category
            for row in unusable
        )
        for family, category in usable_counts
    }
    assert unusable_counts == {
        ("spatial_operation_instruction", "spatial_relative_reference"): 5,
        ("spatial_operation_instruction", "spatial_distance_reference"): 0,
        ("spatial_operation_instruction", "complex_spatial_reasoning"): 1,
        ("spatial_relation_qa", "spatial_relative_relation"): 4,
        ("spatial_relation_qa", "spatial_distance"): 1,
        ("spatial_relation_qa", "complex_spatial_reasoning"): 1,
        ("spatial_relation_qa", "operation_state"): 0,
    }


@pytest.mark.parametrize("episode_idx", [31163, 37516, 83793, 9082])
def test_open_close_uses_furniture_parts_not_loose_objects(episode_idx: int) -> None:
    ref = EpisodeRef("fractal", episode_idx)
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()

    operation = [
        row for row in plan.candidates
        if row["task_family"] == "spatial_operation_instruction"
    ]
    relative = [
        row for row in operation
        if row["category"] == "spatial_relative_reference"
    ]
    assert not any(
        row["subtype"] == "articulated_single_part_description"
        for row in operation
    )
    deterministic_relative = [
        row for row in relative
        if row["semantic_contract"].get("generation_mode")
        != "model_visual_relative"
    ]
    assert all(
        row["subtype"] == "articulated_part_counting"
        for row in deterministic_relative
    )
    for row in deterministic_relative:
        assert row["evidence"]["loose_tabletop_objects_excluded"] is True
        assert row["semantic_contract"]["reference_side"] == "operated_furniture_part"
    for row in relative:
        if row["semantic_contract"].get("generation_mode") == "model_visual_relative":
            assert row["semantic_contract"]["requested_subcategory"] in {
                "1.a_relation_simple",
                "1.b_comparison",
                "1.c_counting",
                "motion_direction",
            }


@pytest.mark.parametrize(
    "ref",
    [EpisodeRef("bridge", 1), EpisodeRef("bridge", 20), EpisodeRef("fractal", 21230)],
)
def test_operation_references_pass_recorded_strikeout_test(ref: EpisodeRef) -> None:
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()

    for row in plan.candidates:
        if row["task_family"] != "spatial_operation_instruction":
            continue
        contract = row["semantic_contract"]
        role = contract["constraint_role"]
        if contract.get("generation_mode") == "model_visual_relative":
            assert role == "visual_generation"
            assert contract["internal_clean_rgb_reasoning_required"] is True
            continue
        if row["category"] == "spatial_relative_reference":
            assert role == "referent_disambiguation"
            assert contract["expected_reference_mode"] == "disambiguating"
        if role != "referent_disambiguation":
            assert role in {"motion_specification", "goal_specification"}
            continue
        assert contract["expected_reference_mode"] == "disambiguating"
        strikeout = row["evidence"]["strikeout_test"]
        assert strikeout["candidate_count_without_spatial_constraint"] >= 2
        assert strikeout["match_count_with_spatial_constraint"] == 1
        assert (
            strikeout["matching_instance_ids_with_spatial_constraint"]
            == row["resolved_instance_ids"]
        )
        assert strikeout["spatial_constraint_required_for_unique_reference"] is True


def test_single_operable_object_is_not_rescued_by_surface_region() -> None:
    ref = EpisodeRef("bridge", 44863)
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()
    assert not any(
        row["task_family"] == "spatial_operation_instruction"
        and row["subtype"] == "support_edge_region"
        for row in plan.candidates
    )


def test_bridge_26221_does_not_recreate_the_incomplete_mixed_object_count() -> None:
    ref = EpisodeRef("bridge", 26221)
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()
    assert plan.context["object_inventory_prior"]["closed_world"] is False
    assert "blue_plastic_cup_01" in (
        plan.context["object_inventory_prior"]["mask_cache_rows_not_retained"]
    )
    assert not any(
        (row.get("semantic_contract") or {}).get("set_label")
        == "visible tabletop objects"
        for row in plan.candidates
    )


def test_bridge_33460_requests_two_weighted_operation_counts() -> None:
    ref = EpisodeRef("bridge", 33460)
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()
    counting = [
        row for row in plan.candidates
        if row["task_family"] == "spatial_operation_instruction"
        and (row.get("semantic_contract") or {}).get("requested_subcategory")
        == "1.c_counting"
    ]
    assert len(counting) == 2
    assert counting[0]["semantic_contract"][
        "nonfirst_ordinal_is_diversity_tiebreaker_only"
    ] is True
    assert "if the referent is first, say first" in counting[0][
        "semantic_contract"
    ]["instruction_goal"]
    assert "temporal tag union, not a simultaneous object list" in counting[0][
        "semantic_contract"
    ]["instruction_goal"]
    assert counting[1]["semantic_contract"]["opposite_direction_is_distinct"] is True
    assert counting[1]["semantic_contract"]["counting_priority"] == (
        "secondary_reverse_preferred"
    )


def test_bridge_12570_never_uses_the_plate_destination_as_operated_candidate() -> None:
    ref = EpisodeRef("bridge", 12570)
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()

    operation = [
        row for row in plan.candidates
        if row["task_family"] == "spatial_operation_instruction"
    ]
    assert operation
    for row in operation:
        contract = row.get("semantic_contract") or {}
        # The plate may remain a landmark, but never one side of an explicit choice
        # for which object receives the original put action.
        assert "blue plate" not in (contract.get("candidate_labels") or [])
        strikeout = (row.get("evidence") or {}).get("strikeout_test") or {}
        candidates = set(
            strikeout.get("candidate_instance_ids_without_spatial_constraint") or []
        )
        if contract.get("constraint_role") == "referent_disambiguation":
            assert "blue_plate_01" not in candidates


def test_fractal_23892_keeps_drawer_as_source_landmark_not_target_choice() -> None:
    ref = EpisodeRef("fractal", 23892)
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()

    operation = [
        row for row in plan.candidates
        if row["task_family"] == "spatial_operation_instruction"
    ]
    assert any("middle drawer" in row["landmark_labels"] for row in operation)
    for row in operation:
        contract = row.get("semantic_contract") or {}
        assert "middle drawer" not in (contract.get("candidate_labels") or [])
        strikeout = (row.get("evidence") or {}).get("strikeout_test") or {}
        candidates = set(
            strikeout.get("candidate_instance_ids_without_spatial_constraint") or []
        )
        if contract.get("constraint_role") == "referent_disambiguation":
            assert "middle_drawer_01" not in candidates


def test_authoritative_success_counts_when_release_is_mounted() -> None:
    bridge = resolve_source(EpisodeRef("bridge", 1))
    fractal = resolve_source(EpisodeRef("fractal", 21230))
    if bridge.errors() or fractal.errors():
        pytest.skip("production releases are not mounted")
    assert len(successful_episode_ids("bridge")) == 21081
    assert len(successful_episode_ids("fractal")) == 29051


def _candidate() -> dict:
    return {
        "slot_id": "2.2.dist.01",
        "semantic_checksum": "0123456789abcdef",
        "task_family": "spatial_relation_qa",
        "category": "spatial_distance",
        "subtype": "direction_plus_distance",
        "question_format": "direct_answer",
        "frame_refs": {"kind": "single", "frames": [3]},
        "resolved_instance_ids": ["apple_01"],
        "landmark_instance_ids": ["cup_01"],
        "resolved_labels": ["apple"],
        "landmark_labels": ["cup"],
        "metric": {"value_cm": 12},
        "confidence": 0.9,
        "evidence": {},
        "semantic_contract": {"answer_direction_code": "left"},
        "options_contract": [],
        "correct_option": None,
    }


def _reply_pair() -> dict:
    return {
        "slot_id": "2.2.dist.01",
        "semantic_checksum": "0123456789abcdef",
        "resolved_instance_ids": ["apple_01"],
        "landmark_instance_ids": ["cup_01"],
        "reference_mode": None,
        "disambiguation": None,
        "uses_unnumbered": [],
        "question_en": "[Frame 3] Where is the apple relative to the cup, and about how far away is it?",
        "answer_en": "The apple is about 12 cm to the left of the cup.",
        "options_en": [],
        "correct_option": None,
        "rationale_en": None,
        "visual_grounding": None,
        "refused_reason": None,
    }


@pytest.mark.parametrize("subtype", [
    "direction_plus_metric_reference", "destination_direction_plus_metric",
    "direction_plus_distance", "viewpoint_change", "pairwise_viewpoint_change",
    "camera_rotation", "pairwise_camera_rotation", "relation_composition",
])
def test_model_input_does_not_lock_a_computed_direction_or_transform(subtype: str) -> None:
    candidate = _candidate()
    candidate["subtype"] = subtype
    candidate["category"] = (
        "spatial_distance" if "metric" in subtype or subtype == "direction_plus_distance"
        else "complex_spatial_reasoning"
    )
    candidate["semantic_contract"].update({
        "instruction_goal": "MUST say left even when the RGB shows right.",
        "question_goal": "MUST use the calculated front relation.",
        "camera_turn": "right", "camera_rotation_degrees": -90,
        "viewpoint_origin_label": "cup", "facing_label": "bowl",
        "premise_1_direction": "front", "premise_2_direction": "left",
    })
    candidate["evidence"] = {
        "source": {"instance_id": "apple_01", "center_base_m": [0.2, 0.1, 0.0]},
        "direction_code": "left", "composed_answer_direction": "front-left",
    }
    candidate["rationale_facts"] = ["The calculated answer must be left."]
    original = copy.deepcopy(candidate)
    plan = RulePlan(
        ref=EpisodeRef("bridge", 9900), eligibility={}, keyframes=[],
        candidates=[candidate], planning_refusals=[], quotas={},
        context={"coordinate_frame": {"x_positive": "front"}},
    )

    payload = json.loads(render_user(plan, {}))
    rendered = payload["candidates"][0]
    prior = rendered.pop("computed_direction_prior")
    assert prior["semantic_contract"]["answer_direction_code"] == "left"
    assert prior["evidence"]["composed_answer_direction"] == "front-left"
    assert rendered["semantic_contract"]["camera_turn"] == "right"
    assert rendered["semantic_contract"]["camera_rotation_degrees"] == -90
    assert rendered["semantic_contract"]["viewpoint_origin_label"] == "cup"
    assert rendered["metric"] == original["metric"]
    assert rendered["frame_refs"] == original["frame_refs"]
    assert rendered["resolved_instance_ids"] == original["resolved_instance_ids"]
    assert rendered["landmark_instance_ids"] == original["landmark_instance_ids"]
    assert rendered["evidence"]["source"] == original["evidence"]["source"]
    if subtype in {
        "direction_plus_metric_reference", "destination_direction_plus_metric",
        "direction_plus_distance",
    }:
        roles = rendered["semantic_contract"]["rgb_direction_roles"]
        assert roles["subject_instance_ids"] == ["apple_01"]
        assert roles["reference_instance_ids"] == ["cup_01"]
        assert roles["observation_frame"] == 3
    assert "left" not in json.dumps(rendered)
    assert "MUST" not in json.dumps(payload)
    assert "coordinate_frame" not in payload
    assert payload["metric_coordinate_frame"]["definition"] == plan.context["coordinate_frame"]
    assert candidate == original  # Rendering must not mutate the stored plan.


def test_final_metric_reference_cannot_become_an_initial_object_selector() -> None:
    candidate = _candidate()
    candidate.update({
        "task_family": "spatial_operation_instruction",
        "subtype": "destination_direction_plus_metric",
        "frame_refs": {"kind": "range", "frames": [0, 32]},
    })
    plan = RulePlan(
        ref=EpisodeRef("fractal", 19048), eligibility={}, keyframes=[],
        candidates=[candidate], planning_refusals=[], quotas={}, context={},
    )
    rendered = json.loads(render_user(plan, {}))["candidates"][0]
    contract = rendered["semantic_contract"]
    assert contract["rgb_direction_roles"]["observation_frame"] == 32
    assert "not a selector of an object in F0" in contract["instruction_goal"]
    assert rendered["metric"] == candidate["metric"]


def test_default_delivery_keeps_rgb_corrected_direction_without_changing_distance() -> None:
    candidate = _candidate()  # The planner incorrectly proposes left.
    candidate["semantic_contract"]["computed_directions_are_priors"] = True
    answer = "The apple's center is about 12 cm to the right of the cup's center."
    reply = {"pairs": [{
        "task_type": candidate["slot_id"], "accepted": True,
        "english_qa": {
            "question": "[Frame 3] In which direction and about how far is the apple from the cup?",
            "answer": answer,
        },
    }]}
    result = _reconcile_and_validate(reply, [candidate])
    assert result["counts"]["kept"] == 1
    delivered = result["qa_pairs"][0]
    assert delivered["answer_en"] == answer
    assert delivered["metric"] == {"value_cm": 12}
    assert delivered["semantic_contract"]["computed_directions_are_priors"] is True
    assert delivered["validation_disposition"] == "audit_only_model_accepted"


def _reply(
    *pairs: dict,
    inventory_complete: bool = True,
    action_status: str = "consistent",
    faults: list[dict] | None = None,
    unnumbered: list[dict] | None = None,
) -> dict:
    return {
        "object_inventory_complete": inventory_complete,
        "action_target_audit": {
            "status": action_status,
            "detail": "The demonstrated action agrees with the supplied operated object.",
        },
        "faults": faults or [],
        "unnumbered_objects": unnumbered or [],
        "pairs": list(pairs),
        "episode_notes": None,
    }


def test_delivery_prefers_two_valid_operation_counting_pairs() -> None:
    def pair(slot: str, category: str, subcategory: str) -> dict:
        return {
            "slot_id": slot,
            "task_family": "spatial_operation_instruction",
            "category": category,
            "taxonomy": {"subcategory": subcategory},
        }

    validated = [
        pair("2.1.rel.01", "spatial_relative_reference", "simple_relation"),
        pair("2.1.rel.02", "spatial_relative_reference", "comparison"),
        pair("2.1.rel.03", "spatial_relative_reference", "counting"),
        pair("2.1.rel.04", "spatial_relative_reference", "counting"),
        pair("2.1.dist.01", "spatial_distance_reference", "relative_direction_and_distance"),
        pair("2.1.dist.02", "spatial_distance_reference", "self_motion"),
        pair("2.1.complex.01", "complex_spatial_reasoning", "camera_rotation"),
    ]
    kept, _, _ = _select_delivery(validated)
    assert len(kept) == 6
    assert sum(
        (row.get("taxonomy") or {}).get("subcategory") == "counting"
        for row in kept
    ) == 2


def test_delivery_keeps_final_landing_and_destination_metric_when_supported() -> None:
    def pair(
        slot: str,
        category: str,
        subcategory: str,
        *,
        subtype: str = "stub",
        semantic_contract: dict | None = None,
    ) -> dict:
        return {
            "slot_id": slot,
            "task_family": "spatial_operation_instruction",
            "category": category,
            "subtype": subtype,
            "taxonomy": {"subcategory": subcategory},
            "semantic_contract": semantic_contract or {},
        }

    validated = [
        pair(
            "2.1.rel.01", "spatial_relative_reference", "simple_relation",
            subtype="visual_prospective_goal_location_request",
        ),
        pair("2.1.rel.02", "spatial_relative_reference", "comparison"),
        pair("2.1.rel.03", "spatial_relative_reference", "counting"),
        pair("2.1.rel.04", "spatial_relative_reference", "counting"),
        pair("2.1.rel.05", "spatial_relative_reference", "simple_relation"),
        pair(
            "2.1.dist.01", "spatial_distance_reference",
            "relative_direction_and_distance",
            semantic_contract={"reference_side": "operated_object"},
        ),
        pair(
            "2.1.dist.02", "spatial_distance_reference",
            "relative_direction_and_distance",
            subtype="destination_direction_plus_metric",
            semantic_contract={
                "reference_side": "destination",
                "constraint_role": "goal_specification",
            },
        ),
        pair(
            "2.1.complex.01", "complex_spatial_reasoning", "camera_rotation",
            subtype="visual_destination_camera_rotation_request",
        ),
    ]

    kept, _, _ = _select_delivery(validated)
    assert len(kept) == 6
    assert sum(
        row["category"] == "spatial_relative_reference" for row in kept
    ) == 3
    assert any(
        row["subtype"] == "visual_prospective_goal_location_request" for row in kept
    )
    assert sum(
        (row.get("taxonomy") or {}).get("subcategory") == "counting"
        for row in kept
    ) >= 1
    kept_distances = [
        row for row in kept if row["category"] == "spatial_distance_reference"
    ]
    assert len(kept_distances) == 2
    assert kept_distances[0]["semantic_contract"]["reference_side"] == "destination"


def test_validator_keeps_exact_semantics_and_rejects_changed_identity() -> None:
    candidate = _candidate()
    reply = _reply(_reply_pair())
    result = reconcile_and_validate(reply, [candidate])
    assert result["counts"]["requested"] == 1
    assert result["counts"]["kept"] == 1
    assert result["counts"]["validated"] == 1
    assert result["counts"]["reserve"] == 0
    assert result["counts"]["rejected"] == 0
    assert result["counts"]["refused"] == 0
    assert result["counts"]["missing"] == 0
    assert result["counts"]["unknown"] == 0
    assert result["counts"]["duplicate"] == 0

    changed = copy.deepcopy(reply)
    changed["pairs"][0]["resolved_instance_ids"] = ["banana_01"]
    result = reconcile_and_validate(changed, [candidate])
    assert result["counts"]["rejected"] == 1
    assert any(
        finding["code"] == "resolved_instance_ids_mismatch"
        for finding in result["rejected_pairs"][0]["findings"]
    )

    changed = copy.deepcopy(reply)
    changed["pairs"][0]["semantic_checksum"] = "ffffffffffffffff"
    result = reconcile_and_validate(changed, [candidate])
    assert result["counts"]["rejected"] == 1
    assert any(
        finding["code"] == "semantic_checksum_mismatch"
        for finding in result["rejected_pairs"][0]["findings"]
    )


def test_validator_defaults_to_audit_only_without_running_semantic_checks() -> None:
    candidate = _candidate()
    pair = _reply_pair()
    pair["resolved_instance_ids"] = ["banana_01"]
    pair["semantic_checksum"] = "model-selected-checksum"
    pair["visual_grounding"] = {"relation": "right"}

    result = _reconcile_and_validate(_reply(pair), [candidate])

    assert result["validation_mode"] == "audit_only"
    assert result["counts"]["kept"] == 1
    assert result["counts"]["completed"] == 1
    assert result["counts"]["validated"] == 0
    assert result["counts"]["rejected"] == 0
    assert result["counts"]["model_accepted_without_post_validation"] == 1
    assert result["counts"]["completed_with_error_findings"] == 0
    assert result["qa_pairs"][0]["validation_disposition"] == (
        "audit_only_model_accepted"
    )
    assert result["qa_pairs"][0]["findings"] == []
    assert result["qa_pairs"][0]["resolved_instance_ids"] == ["banana_01"]
    assert result["qa_pairs"][0]["realized_semantic_checksum"] == (
        "model-selected-checksum"
    )
    assert result["qa_pairs"][0]["visual_grounding"] == {"relation": "right"}


def test_audit_only_rejects_unique_referent_type_leaked_in_question() -> None:
    candidate = _candidate()
    candidate.update({
        "slot_id": "2.1.rel.01",
        "task_family": "spatial_operation_instruction",
        "category": "spatial_relative_reference",
        "subtype": "visual_simple_relation_request",
        "frame_refs": {"kind": "single", "frames": [0]},
        "resolved_instance_ids": ["metal_pot_01"],
        "landmark_instance_ids": [],
        "resolved_labels": ["metal pot"],
        "landmark_labels": [],
        "metric": None,
        "semantic_contract": {
            "constraint_role": "visual_generation",
            "generation_mode": "model_visual_relative",
            "requested_subcategory": "1.a_relation_simple",
            "candidate_scope_policy": "action_predicate_not_leaf_category",
        },
    })
    pair = _reply_pair()
    pair.update({
        "slot_id": "2.1.rel.01",
        "resolved_instance_ids": ["metal_pot_01"],
        "landmark_instance_ids": ["sink_01"],
        "reference_mode": "disambiguating",
        "disambiguation": "The relation rules out the apple.",
        "question_en": "Reach toward the metal pot to the right of the sink.",
        "answer_en": "Reach toward the metal pot.",
        "visual_grounding": {
            "subcategory": "1.a_relation_simple",
            "reference_side": "operated_object",
            "constraint_role": "referent_disambiguation",
            "referent_ref": "tag:1",
            "candidate_refs": ["tag:1", "tag:2"],
            "matching_refs": ["tag:1"],
            "landmark_refs": ["tag:3"],
            "relation": "right",
            "transformed_relation": None,
            "count_set_label": None,
            "count_direction": None,
            "ordinal": None,
            "ordered_refs": [],
        },
    })
    manifest = {
        "numbering": [
            {"tag": 1, "instance_id": "metal_pot_01", "label": "metal pot"},
            {"tag": 2, "instance_id": "apple_01", "label": "apple"},
            {"tag": 3, "instance_id": "sink_01", "label": "sink"},
        ],
    }

    result = _reconcile_and_validate(
        _reply(pair), [candidate], visual_manifest=manifest
    )
    assert result["counts"]["rejected"] == 1
    assert any(
        finding["code"] == "unique_referent_type_leaked_in_question"
        for finding in result["rejected_pairs"][0]["findings"]
    )

    pair["question_en"] = "Reach toward the object to the right of the sink."
    result = _reconcile_and_validate(
        _reply(pair), [candidate], visual_manifest=manifest
    )
    assert result["counts"]["kept"] == 1


def test_audit_only_rejects_descriptive_operation_reference() -> None:
    candidate = _candidate()
    candidate.update({
        "slot_id": "2.1.rel.01",
        "task_family": "spatial_operation_instruction",
        "category": "spatial_relative_reference",
        "subtype": "visual_simple_relation_request",
        "frame_refs": {"kind": "single", "frames": [0]},
        "resolved_instance_ids": ["metal_pot_01"],
        "landmark_instance_ids": [],
        "resolved_labels": ["metal pot"],
        "landmark_labels": [],
        "metric": None,
        "semantic_contract": {
            "constraint_role": "visual_generation",
            "generation_mode": "model_visual_relative",
            "requested_subcategory": "1.a_relation_simple",
        },
    })
    pair = _reply_pair()
    pair.update({
        "slot_id": "2.1.rel.01",
        "resolved_instance_ids": ["metal_pot_01"],
        "landmark_instance_ids": ["stove_01"],
        "reference_mode": "descriptive",
        "question_en": "Reach toward the metal pot on the stove.",
        "answer_en": "Reach toward the metal pot.",
        "visual_grounding": {
            "subcategory": "1.a_relation_simple",
            "reference_side": "operated_object",
            "constraint_role": "descriptive_reference",
            "referent_ref": "tag:1",
            "candidate_refs": ["tag:1"],
            "matching_refs": ["tag:1"],
            "landmark_refs": ["tag:2"],
            "relation": "on",
            "transformed_relation": None,
            "count_set_label": None,
            "count_direction": None,
            "ordinal": None,
            "ordered_refs": [],
        },
    })
    manifest = {
        "numbering": [
            {"tag": 1, "instance_id": "metal_pot_01", "label": "metal pot"},
            {"tag": 2, "instance_id": "stove_01", "label": "stove"},
        ],
    }

    result = _reconcile_and_validate(
        _reply(pair), [candidate], visual_manifest=manifest
    )
    assert result["counts"]["rejected"] == 1
    assert result["counts"]["completed_with_error_findings"] == 1
    assert any(
        finding["code"] == "relaxed_operation_reference_forbidden"
        for finding in result["rejected_pairs"][0]["findings"]
    )


def test_audit_only_honours_model_refusal_without_local_refusal_validation() -> None:
    candidate = _candidate()
    pair = _reply_pair()
    pair["refused_reason"] = "The visual evidence is ambiguous."

    result = _reconcile_and_validate(_reply(pair), [candidate])

    assert result["counts"]["kept"] == 0
    assert result["counts"]["refused"] == 1
    assert result["counts"]["rejected"] == 0
    assert result["refused_pairs"][0]["refused_reason"] == (
        "The visual evidence is ambiguous."
    )
    assert result["refused_pairs"][0]["findings"] == []
    assert result["refused_pairs"][0]["validation_disposition"] == "model_refused"


def test_compact_three_field_reply_materialises_stable_delivery_record() -> None:
    candidate = _candidate()
    reply = {
        "pairs": [
            {
                "task_type": "2.2.dist.01",
                "english_qa": {
                    "question": (
                        "[Frame 3] About how far is the apple from the cup? "
                        "Options: A. 4 cm B. 12 cm C. 25 cm D. 40 cm"
                    ),
                    "answer": "B",
                },
                "accepted": True,
            }
        ]
    }

    result = _reconcile_and_validate(reply, [candidate])

    assert result["counts"]["kept"] == 1
    pair = result["qa_pairs"][0]
    assert pair["slot_id"] == candidate["slot_id"]
    assert pair["semantic_checksum"] == candidate["semantic_checksum"]
    assert pair["realized_semantic_checksum"] == candidate["semantic_checksum"]
    assert pair["question_en"] == "[Frame 3] About how far is the apple from the cup?"
    assert pair["options_en"] == [
        "A. 4 cm",
        "B. 12 cm",
        "C. 25 cm",
        "D. 40 cm",
    ]
    assert pair["answer_en"] == "B"
    assert pair["correct_option"] == "B"
    assert pair["visual_grounding"] is None
    assert result["action_target_audit"] is None


def test_compact_false_decision_needs_no_refusal_text() -> None:
    candidate = _candidate()
    reply = {
        "pairs": [
            {
                "task_type": candidate["slot_id"],
                "english_qa": None,
                "accepted": False,
            }
        ]
    }

    result = _reconcile_and_validate(reply, [candidate])

    assert result["counts"]["kept"] == 0
    assert result["counts"]["refused"] == 1
    assert result["refused_pairs"][0]["refused_reason"] == "model_refused"
    assert result["refused_pairs"][0]["validation_disposition"] == "model_refused"


def test_validator_rejects_operation_reference_without_real_disambiguation() -> None:
    candidate = _candidate()
    candidate.update({
        "task_family": "spatial_operation_instruction",
        "category": "spatial_relative_reference",
        "metric": None,
        "semantic_contract": {
            "constraint_role": "referent_disambiguation",
            "expected_reference_mode": "disambiguating",
        },
        "evidence": {
            "strikeout_test": {
                "candidate_instance_ids_without_spatial_constraint": ["apple_01"],
                "candidate_count_without_spatial_constraint": 1,
                "matching_instance_ids_with_spatial_constraint": ["apple_01"],
                "match_count_with_spatial_constraint": 1,
                "spatial_constraint_required_for_unique_reference": False,
            }
        },
    })
    pair = _reply_pair()
    pair.update({
        "reference_mode": "disambiguating",
        "disambiguation": "It rules out the other supplied object.",
        "question_en": "Pick up the object to the left of the cup.",
        "answer_en": "Pick up the apple.",
    })
    result = reconcile_and_validate(_reply(pair), [candidate])
    assert result["counts"]["rejected"] == 1
    codes = {
        finding["code"]
        for finding in result["rejected_pairs"][0]["findings"]
    }
    assert "strikeout_candidate_count_below_two" in codes
    assert "spatial_constraint_not_required" in codes


def test_validator_keeps_strict_distance_reference_metadata() -> None:
    candidate = _candidate()
    candidate.update({
        "task_family": "spatial_operation_instruction",
        "category": "spatial_distance_reference",
        "semantic_contract": {
            "constraint_role": "referent_disambiguation",
            "expected_reference_mode": "disambiguating",
            "direction_code": "left",
        },
        "evidence": {
            "strikeout_test": {
                "candidate_instance_ids_without_spatial_constraint": [
                    "apple_01", "banana_01",
                ],
                "candidate_count_without_spatial_constraint": 2,
                "matching_instance_ids_with_spatial_constraint": ["apple_01"],
                "match_count_with_spatial_constraint": 1,
                "spatial_constraint_required_for_unique_reference": True,
            }
        },
    })
    pair = _reply_pair()
    pair.update({
        "reference_mode": "disambiguating",
        "disambiguation": "The constraint rules out the banana.",
        "question_en": "Pick up the object about 12 cm left of the cup.",
        "answer_en": "Pick up the apple.",
    })
    result = reconcile_and_validate(_reply(pair), [candidate])
    assert result["counts"]["kept"] == 1


def test_validator_checks_motion_direction_in_answer() -> None:
    candidate = _candidate()
    candidate.update({
        "task_family": "spatial_operation_instruction",
        "category": "spatial_distance_reference",
        "subtype": "self_motion",
        "semantic_contract": {
            "constraint_role": "motion_specification",
            "direction_code": "behind-right",
        },
    })
    pair = _reply_pair()
    pair.update({
        "question_en": "How should the robot move the apple?",
        "answer_en": "Move the apple about 12 cm toward the rear-right.",
    })
    result = reconcile_and_validate(_reply(pair), [candidate])
    assert result["counts"]["kept"] == 1


def test_validator_accepts_hyphenated_label_modifier() -> None:
    candidate = _candidate()
    candidate["semantic_contract"] = {"answer_label": "blue handle utensil"}
    pair = _reply_pair()
    pair["answer_en"] = "The blue-handled utensil is about 12 cm to the left."
    result = reconcile_and_validate(_reply(pair), [candidate])
    assert result["counts"]["kept"] == 1


def test_multiple_choice_answers_are_the_letter_only() -> None:
    candidate = _candidate()
    candidate.update({
        "slot_id": "2.2.rel.01",
        "category": "spatial_relative_relation",
        "subtype": "simple_relation",
        "question_format": "multiple_choice",
        "metric": None,
        "correct_option": "B",
        "options_contract": [
            {"letter": "A", "semantic": "left"},
            {"letter": "B", "semantic": "right"},
            {"letter": "C", "semantic": "front"},
            {"letter": "D", "semantic": "behind"},
        ],
        "semantic_contract": {"answer_direction_code": "right"},
    })
    pair = _reply_pair()
    pair.update({
        "slot_id": "2.2.rel.01",
        "question_en": "[Frame 3] Where is the apple relative to the cup?",
        "answer_en": "B",
        "options_en": ["A. left", "B. right", "C. in front of", "D. behind"],
        "correct_option": "B",
    })
    result = reconcile_and_validate(_reply(pair), [candidate])
    assert result["counts"]["kept"] == 1

    pair["answer_en"] = "B. right"
    result = reconcile_and_validate(_reply(pair), [candidate])
    assert result["counts"]["rejected"] == 1
    assert any(
        finding["code"] == "mcq_answer_en_not_letter_only"
        for finding in result["rejected_pairs"][0]["findings"]
    )


def test_validator_requires_episode_visual_audit() -> None:
    result = reconcile_and_validate({"pairs": [_reply_pair()]}, [_candidate()])
    assert result["counts"]["rejected"] == 1
    codes = {
        finding["code"]
        for finding in result["rejected_pairs"][0]["findings"]
    }
    assert "object_inventory_audit_missing" in codes
    assert "action_target_audit_missing" in codes


def test_validator_preserves_only_sure_referenced_unnumbered_objects() -> None:
    unnumbered = [{
        "ref": "A",
        "label": "orange carrot",
        "where": "left of the numbered pot",
        "confidence": "sure",
    }]
    pair = _reply_pair()
    pair["uses_unnumbered"] = ["A"]
    result = reconcile_and_validate(
        _reply(pair, inventory_complete=False, unnumbered=unnumbered),
        [_candidate()],
    )
    assert result["counts"]["kept"] == 1
    assert result["qa_pairs"][0]["uses_unnumbered"] == ["A"]
    assert result["unnumbered_objects"] == unnumbered

    pair["uses_unnumbered"] = ["B"]
    result = reconcile_and_validate(
        _reply(pair, inventory_complete=False, unnumbered=unnumbered),
        [_candidate()],
    )
    assert result["counts"]["rejected"] == 1
    assert any(
        finding["code"] == "unknown_or_unsure_unnumbered_ref"
        for finding in result["rejected_pairs"][0]["findings"]
    )


def test_inventory_can_be_candidate_complete_with_unrelated_unnumbered_objects() -> None:
    """The completeness flag is scoped to requested candidates, not the whole RGB."""
    unnumbered = [{
        "ref": "A",
        "label": "laptop",
        "where": "at the far-left edge of the counter",
        "confidence": "sure",
    }]
    result = reconcile_and_validate(
        _reply(_reply_pair(), inventory_complete=True, unnumbered=unnumbered),
        [_candidate()],
    )
    assert result["counts"]["kept"] == 1
    assert result["audit_findings"] == []


def test_validator_blocks_a_completed_pair_that_depends_on_a_bad_mask() -> None:
    manifest = {
        "numbering": [
            {"tag": 1, "instance_id": "apple_01"},
            {"tag": 2, "instance_id": "cup_01"},
        ]
    }
    faults = [{
        "numbers": [1],
        "kind": "spurious",
        "detail": "The badge covers bare countertop rather than an apple.",
    }]
    result = reconcile_and_validate(
        _reply(_reply_pair(), faults=faults),
        [_candidate()],
        visual_manifest=manifest,
    )
    assert result["counts"]["rejected"] == 1
    assert any(
        finding["code"] == "completed_pair_depends_on_blocking_mask_fault"
        for finding in result["rejected_pairs"][0]["findings"]
    )

    faults[0]["kind"] = "partial"
    result = reconcile_and_validate(
        _reply(_reply_pair(), faults=faults),
        [_candidate()],
        visual_manifest=manifest,
    )
    assert result["counts"]["kept"] == 1


def test_validator_blocks_action_pairs_when_visual_target_is_not_verified() -> None:
    candidate = _candidate()
    candidate.update({
        "task_family": "spatial_operation_instruction",
        "category": "spatial_distance_reference",
        "semantic_contract": {
            "constraint_role": "referent_disambiguation",
            "expected_reference_mode": "disambiguating",
            "direction_code": "left",
        },
        "evidence": {
            "strikeout_test": {
                "candidate_instance_ids_without_spatial_constraint": [
                    "apple_01", "banana_01",
                ],
                "matching_instance_ids_with_spatial_constraint": ["apple_01"],
                "spatial_constraint_required_for_unique_reference": True,
            }
        },
    })
    pair = _reply_pair()
    pair.update({
        "reference_mode": "disambiguating",
        "disambiguation": "The constraint rules out the banana.",
        "question_en": "Pick up the object about 12 cm left of the cup.",
        "answer_en": "Pick up the apple.",
    })
    result = reconcile_and_validate(
        _reply(pair, action_status="mismatch"), [candidate]
    )
    assert result["counts"]["rejected"] == 1
    assert any(
        finding["code"] == "completed_pair_depends_on_unverified_action_target"
        for finding in result["rejected_pairs"][0]["findings"]
    )


def _visual_count_candidate() -> dict:
    candidate = _candidate()
    candidate.update({
        "slot_id": "2.1.rel.01",
        "task_family": "spatial_operation_instruction",
        "category": "spatial_relative_reference",
        "subtype": "visual_counting_request",
        "taxonomy": {
            "section": "2.1",
            "category": "2.1.1",
            "subcategory": "counting",
        },
        "metric": None,
        "semantic_contract": {
            "constraint_role": "visual_generation",
            "generation_mode": "model_visual_relative",
            "requested_subcategory": "1.c_counting",
            "internal_clean_rgb_reasoning_required": True,
        },
    })
    return candidate


def _visual_count_pair() -> dict:
    pair = _reply_pair()
    pair.update({
        "slot_id": "2.1.rel.01",
        "reference_mode": "disambiguating",
        "disambiguation": "The ordinal rules out the banana.",
        "question_en": (
            "Counting the fruit from left to right, pick up the second one."
        ),
        "answer_en": "Pick up the apple.",
        "visual_grounding": {
            "subcategory": "1.c_counting",
            "reference_side": "operated_object",
            "constraint_role": "referent_disambiguation",
            "referent_ref": "tag:2",
            "candidate_refs": ["tag:1", "tag:2"],
            "matching_refs": ["tag:2"],
            "landmark_refs": [],
            "relation": "counting",
            "count_set_label": "fruit",
            "count_direction": "from left to right",
            "ordinal": 2,
            "ordered_refs": ["tag:1", "tag:2"],
        },
    })
    return pair


def _visual_count_manifest() -> dict:
    return {
        "numbering": [
            {"tag": 1, "instance_id": "banana_01", "label": "banana"},
            {"tag": 2, "instance_id": "apple_01", "label": "apple"},
        ],
        "visible_tags_by_frame": {3: [1, 2]},
        "mask_measurements_by_frame": {
            3: [
                {"tag": 1, "centroid_px": [20.0, 40.0]},
                {"tag": 2, "centroid_px": [80.0, 42.0]},
            ]
        },
    }


def test_audit_only_keeps_visually_corrected_unnumbered_operation_target() -> None:
    candidate = _visual_count_candidate()
    candidate.update({
        "subtype": "visual_simple_relation_request",
        "resolved_instance_ids": [],
        "resolved_labels": [],
        "semantic_contract": {
            **candidate["semantic_contract"],
            "requested_subcategory": "1.a_relation_simple",
            "original_instruction": "Move the can to the right of the silver pot.",
            "visual_target_correction_allowed": True,
            "metric_target_substitution_forbidden": True,
        },
    })
    pair = _reply_pair()
    pair.update({
        "slot_id": "2.1.rel.01",
        "resolved_instance_ids": ["unnumbered:A"],
        "landmark_instance_ids": ["blue_fork_01"],
        "reference_mode": "disambiguating",
        "disambiguation": "The relation uniquely selects the can.",
        "uses_unnumbered": ["A"],
        "question_en": (
            "Move the object immediately left of the blue fork to the right of "
            "the silver pot."
        ),
        "answer_en": "Move the can to the right of the silver pot.",
        "visual_grounding": {
            "subcategory": "1.a_relation_simple",
            "reference_side": "operated_object",
            "constraint_role": "referent_disambiguation",
            "referent_ref": "unnumbered:A",
            "candidate_refs": ["unnumbered:A", "tag:2"],
            "matching_refs": ["unnumbered:A"],
            "landmark_refs": ["tag:3"],
            "relation": "left",
        },
    })
    reply = _reply(
        pair,
        inventory_complete=False,
        action_status="corrected",
        unnumbered=[{
            "ref": "A",
            "label": "can",
            "where": "immediately left of the blue fork",
            "confidence": "sure",
        }],
    )
    reply["action_target_audit"].update({
        "upstream_target_ref": "tag:1",
        "operated_target_ref": "unnumbered:A",
        "operated_target_label": "can",
        "detail": "The can, not the metal pot, is the instructed and moved object.",
    })
    manifest = {
        "numbering": [
            {"tag": 1, "instance_id": "metal_pot_01", "label": "metal pot"},
            {"tag": 2, "instance_id": "yellow_cloth_01", "label": "yellow cloth"},
            {"tag": 3, "instance_id": "blue_fork_01", "label": "blue fork"},
        ]
    }

    result = _reconcile_and_validate(reply, [candidate], manifest)

    assert result["validation_mode"] == "audit_only"
    assert result["counts"]["kept"] == 1
    kept = result["qa_pairs"][0]
    assert kept["resolved_instance_ids"] == ["unnumbered:A"]
    assert kept["resolved_labels"] == ["can"]
    assert result["action_target_audit"]["status"] == "corrected"
    assert result["action_target_audit"]["operated_target_ref"] == "unnumbered:A"

    strict_result = _reconcile_and_validate(
        reply, [candidate], manifest, strict_validation=True
    )
    assert strict_result["counts"]["kept"] == 1


def _visual_scene_simple_candidate() -> dict:
    candidate = _candidate()
    candidate.update({
        "slot_id": "2.2.rel.01",
        "task_family": "spatial_relation_qa",
        "category": "spatial_relative_relation",
        "subtype": "visual_scene_simple_relation_request",
        "question_format": "direct_answer",
        "frame_refs": {"kind": "single", "frames": [3]},
        "resolved_instance_ids": [],
        "landmark_instance_ids": [],
        "resolved_labels": [],
        "landmark_labels": [],
        "metric": None,
        "semantic_contract": {
            "constraint_role": "visual_generation",
            "generation_mode": "model_visual_relative",
            "requested_subcategory": "1.a_relation_simple",
            "internal_clean_rgb_reasoning_required": True,
            "frame_prefix_required": True,
        },
    })
    return candidate


def _visual_scene_simple_pair(question: str) -> dict:
    pair = _reply_pair()
    pair.update({
        "slot_id": "2.2.rel.01",
        "resolved_instance_ids": ["apple_01"],
        "landmark_instance_ids": ["cup_01"],
        "question_en": question,
        "answer_en": "The apple is to the right of the cup.",
        "visual_grounding": {
            "subcategory": "1.a_relation_simple",
            "reference_side": "scene_subject",
            "constraint_role": "scene_question",
            "referent_ref": "tag:2",
            "candidate_refs": ["tag:2"],
            "matching_refs": ["tag:2"],
            "landmark_refs": ["tag:1"],
            "relation": "right",
            "count_set_label": None,
            "count_direction": None,
            "ordinal": None,
            "ordered_refs": [],
        },
    })
    return pair


def test_visual_scene_simple_relation_requires_an_explicit_axis() -> None:
    candidate = _visual_scene_simple_candidate()
    manifest = _visual_count_manifest()
    accepted = reconcile_and_validate(
        _reply(_visual_scene_simple_pair(
            "[Frame 3] Is the apple to the left or right of the cup?"
        )),
        [candidate],
        visual_manifest=manifest,
    )
    assert accepted["counts"]["kept"] == 1

    ambiguous = reconcile_and_validate(
        _reply(_visual_scene_simple_pair(
            "[Frame 3] Where is the apple relative to the cup?"
        )),
        [candidate],
        visual_manifest=manifest,
    )
    assert ambiguous["counts"]["rejected"] == 1
    assert any(
        finding["code"] == "visual_scene_question_not_axis_specific"
        for finding in ambiguous["rejected_pairs"][0]["findings"]
    )


def _visual_camera_candidate() -> dict:
    candidate = _candidate()
    candidate.update({
        "slot_id": "2.2.complex.01",
        "task_family": "spatial_relation_qa",
        "category": "complex_spatial_reasoning",
        "subtype": "camera_rotation",
        "question_format": "direct_answer",
        "frame_refs": {"kind": "single", "frames": [3]},
        "resolved_instance_ids": ["apple_01"],
        "landmark_instance_ids": ["cup_01"],
        "resolved_labels": ["apple"],
        "landmark_labels": ["cup"],
        "metric": None,
        "semantic_contract": {
            "constraint_role": "visual_generation",
            "generation_mode": "model_visual_relative",
            "requested_subcategory": "camera_rotation",
            "internal_clean_rgb_reasoning_required": True,
            "camera_turn": "right",
        "camera_rotation_degrees": -90,
            "fixed_source_instance_id": "apple_01",
            "fixed_landmark_instance_id": "cup_01",
            "frame_prefix_required": True,
        },
    })
    return candidate


def _visual_camera_pair() -> dict:
    pair = _reply_pair()
    pair.update({
        "slot_id": "2.2.complex.01",
        "resolved_instance_ids": ["apple_01"],
        "landmark_instance_ids": ["cup_01"],
        "question_en": (
            "[Frame 3] If the camera turns right by 90 degrees, where is the "
            "apple relative to the cup?"
        ),
        "answer_en": "The apple is in front of the cup.",
        "rationale_en": (
            "The apple is currently to the right of the cup. "
            "After a 90-degree right turn, current right becomes front."
        ),
        "visual_grounding": {
            "subcategory": "camera_rotation",
            "reference_side": "scene_subject",
            "constraint_role": "scene_question",
            "referent_ref": "tag:2",
            "candidate_refs": ["tag:2"],
            "matching_refs": ["tag:2"],
            "landmark_refs": ["tag:1"],
            "relation": "right",
            "transformed_relation": "front",
            "count_set_label": None,
            "count_direction": None,
            "ordinal": None,
            "ordered_refs": [],
        },
    })
    return pair


def test_strict_validator_accepts_visual_destination_camera_contract() -> None:
    candidate = _candidate()
    candidate.update({
        "slot_id": "2.1.complex.01",
        "task_family": "spatial_operation_instruction",
        "category": "complex_spatial_reasoning",
        "subtype": "visual_destination_camera_rotation_request",
        "question_format": "direct_answer",
        "frame_refs": {"kind": "single", "frames": [3]},
        "resolved_instance_ids": ["apple_01"],
        "landmark_instance_ids": [],
        "resolved_labels": ["apple"],
        "landmark_labels": [],
        "metric": None,
        "semantic_contract": {
            "constraint_role": "visual_generation",
            "generation_mode": "model_visual_relative",
            "requested_subcategory": "camera_rotation",
            "allowed_reference_sides": ["destination_location"],
            "internal_clean_rgb_reasoning_required": True,
            "camera_turn": "right",
            "camera_rotation_degrees": -90,
        },
    })
    pair = _reply_pair()
    pair.update({
        "slot_id": "2.1.complex.01",
        "resolved_instance_ids": ["apple_01"],
        "landmark_instance_ids": ["cup_01"],
        "question_en": (
            "After the camera turns right by 90 degrees, place the apple at the "
            "requested location in front of the cup."
        ),
        "answer_en": "I will place the apple at the requested destination.",
        "rationale_en": (
            "The destination is currently to the right of the cup. "
            "After a right turn, current right becomes front."
        ),
        "visual_grounding": {
            "subcategory": "camera_rotation",
            "reference_side": "destination_location",
            "constraint_role": "goal_specification",
            "referent_ref": "location",
            "candidate_refs": [],
            "matching_refs": [],
            "landmark_refs": ["tag:1"],
            "relation": "right",
            "transformed_relation": "front",
            "count_set_label": None,
            "count_direction": None,
            "ordinal": None,
            "ordered_refs": [],
        },
    })
    manifest = {
        "numbering": [
            {"tag": 1, "instance_id": "cup_01", "label": "cup"},
        ],
        "visible_tags_by_frame": {3: [1]},
        "mask_measurements_by_frame": {3: []},
    }

    result = reconcile_and_validate(
        _reply(pair), [candidate], visual_manifest=manifest
    )
    assert result["counts"]["kept"] == 1


def _visual_camera_manifest() -> dict:
    manifest = copy.deepcopy(_visual_count_manifest())
    manifest["numbering"][0].update({
        "instance_id": "cup_01",
        "label": "cup",
    })
    return manifest


def test_visual_camera_rotation_maps_current_right_to_front_after_right_turn() -> None:
    result = reconcile_and_validate(
        _reply(_visual_camera_pair()),
        [_visual_camera_candidate()],
        visual_manifest=_visual_camera_manifest(),
    )
    assert result["counts"]["kept"] == 1
    pair = result["qa_pairs"][0]
    assert pair["visual_grounding"]["relation"] == "right"
    assert pair["visual_grounding"]["transformed_relation"] == "front"


def test_visual_camera_rotation_rejects_unrotated_answer() -> None:
    pair = _visual_camera_pair()
    pair["answer_en"] = "The apple is to the right of the cup."
    pair["visual_grounding"]["transformed_relation"] = "right"
    result = reconcile_and_validate(
        _reply(pair),
        [_visual_camera_candidate()],
        visual_manifest=_visual_camera_manifest(),
    )
    assert result["counts"]["rejected"] == 1
    codes = {
        finding["code"]
        for finding in result["rejected_pairs"][0]["findings"]
    }
    assert "camera_transformed_relation_mismatch" in codes
    assert "camera_rotation_answer_mismatch" in codes


def test_visual_counting_accepts_complete_left_to_right_grounding() -> None:
    result = reconcile_and_validate(
        _reply(_visual_count_pair()),
        [_visual_count_candidate()],
        visual_manifest=_visual_count_manifest(),
    )
    assert result["counts"]["kept"] == 1
    output = result["qa_pairs"][0]
    assert output["visual_grounding"]["ordered_refs"] == ["tag:1", "tag:2"]
    assert len(output["realized_semantic_checksum"]) == 16


def test_visual_grounding_derives_redundant_unnumbered_usage_without_rejection() -> None:
    pair = _visual_count_pair()
    pair["visual_grounding"].update({
        "candidate_refs": ["unnumbered:A", "tag:2"],
        "ordered_refs": ["unnumbered:A", "tag:2"],
    })
    result = reconcile_and_validate(
        _reply(
            pair,
            unnumbered=[{
                "ref": "A",
                "label": "pear",
                "where": "to the left of the apple",
                "confidence": "sure",
            }],
        ),
        [_visual_count_candidate()],
        visual_manifest=_visual_count_manifest(),
    )
    assert result["counts"]["kept"] == 1
    output = result["qa_pairs"][0]
    assert output["uses_unnumbered"] == ["A"]
    assert any(
        finding["code"] == "uses_unnumbered_derived_from_visual_grounding"
        and finding["severity"] == "warning"
        for finding in output["findings"]
    )


def test_visual_counting_keeps_gpt_rgb_order_when_sam_centroid_disagrees() -> None:
    pair = _visual_count_pair()
    manifest = _visual_count_manifest()
    manifest["mask_measurements_by_frame"][3][0]["centroid_px"] = [80.0, 40.0]
    manifest["mask_measurements_by_frame"][3][1]["centroid_px"] = [20.0, 42.0]
    result = reconcile_and_validate(
        _reply(pair),
        [_visual_count_candidate()],
        visual_manifest=manifest,
    )
    assert result["counts"]["kept"] == 1
    assert any(
        finding["code"] == "visual_count_order_mismatch"
        and finding["severity"] == "warning"
        for finding in result["qa_pairs"][0]["findings"]
    )


def test_visual_scene_relation_keeps_gpt_rgb_judgment_when_sam_centroid_disagrees() -> None:
    candidate = _visual_scene_simple_candidate()
    pair = _visual_scene_simple_pair(
        "[Frame 3] Is the apple to the left or right of the cup?"
    )
    pair["answer_en"] = "The apple is to the left of the cup."
    pair["visual_grounding"]["relation"] = "left"
    result = reconcile_and_validate(
        _reply(pair),
        [candidate],
        visual_manifest=_visual_count_manifest(),
    )
    assert result["counts"]["kept"] == 1
    assert any(
        finding["code"] == "visual_relation_axis_mismatch"
        and finding["severity"] == "warning"
        for finding in result["qa_pairs"][0]["findings"]
    )


def test_bridge_16182_operation_relations_never_preselect_sam_3d_direction() -> None:
    ref = EpisodeRef("bridge", 16182)
    if resolve_source(ref).errors():
        pytest.skip("production scene-graph roots are not mounted")
    episode, masks, _ = load_source(ref)
    try:
        plan = build_rule_plan(ref, episode, masks)
    finally:
        masks.close()
    relative = [
        row for row in plan.candidates
        if row["task_family"] == "spatial_operation_instruction"
        and row["category"] == "spatial_relative_reference"
    ]
    assert relative
    assert all(
        row["semantic_contract"].get("generation_mode") == "model_visual_relative"
        and row["semantic_contract"].get("spatial_judgment_source") == "clean_rgb_gpt"
        and "relation_code" not in row["semantic_contract"]
        for row in relative
    )
    assert not any(row["subtype"] == "simple_object_relation" for row in relative)


def test_unrelated_bad_mask_inventory_row_does_not_reject_visual_pair() -> None:
    candidate = _visual_count_candidate()
    candidate["evidence"] = {
        "mask_superset_inventory": [
            {"instance_id": "banana_01"},
            {"instance_id": "apple_01"},
            {"instance_id": "bad_fragment_01"},
        ]
    }
    manifest = _visual_count_manifest()
    manifest["numbering"].append({
        "tag": 3,
        "instance_id": "bad_fragment_01",
        "label": "fragment",
    })
    result = reconcile_and_validate(
        _reply(
            _visual_count_pair(),
            faults=[{
                "numbers": [3],
                "kind": "spurious",
                "detail": "The badge covers bare countertop.",
            }],
        ),
        [candidate],
        visual_manifest=manifest,
    )
    assert result["counts"]["kept"] == 1


def test_resolvable_identity_faults_are_visual_only_not_deterministic_fallback() -> None:
    deterministic_manifest = {
        "numbering": [{"tag": 1, "instance_id": "apple_01", "label": "apple"}]
    }
    for kind in ("mislabelled", "merged", "split"):
        faults = [{
            "numbers": [1],
            "kind": kind,
            "resolvable": True,
            "detail": "Clean RGB still identifies exactly one whole fruit.",
        }]
        visual = reconcile_and_validate(
            _reply(_visual_count_pair(), faults=faults),
            [_visual_count_candidate()],
            visual_manifest=_visual_count_manifest(),
        )
        assert visual["counts"]["kept"] == 1, kind

        deterministic = reconcile_and_validate(
            _reply(_reply_pair(), faults=faults),
            [_candidate()],
            visual_manifest=deterministic_manifest,
        )
        assert deterministic["counts"]["rejected"] == 1, kind
        assert any(
            finding["code"] == "completed_pair_depends_on_blocking_mask_fault"
            for finding in deterministic["rejected_pairs"][0]["findings"]
        ), kind


def test_resolvable_unanchored_faults_still_block_visual_pairs() -> None:
    for kind in ("misplaced", "spurious"):
        faults = [{
            "numbers": [1],
            "kind": kind,
            "resolvable": True,
            "detail": "The reported mask has no trustworthy object anchor.",
        }]
        result = reconcile_and_validate(
            _reply(_visual_count_pair(), faults=faults),
            [_visual_count_candidate()],
            visual_manifest=_visual_count_manifest(),
        )
        assert result["counts"]["rejected"] == 1, kind
        assert any(
            finding["code"] == "visual_grounding_depends_on_blocking_mask_fault"
            for finding in result["rejected_pairs"][0]["findings"]
        ), kind


def test_validator_rejects_and_strips_localized_output_fields() -> None:
    pair = _reply_pair()
    pair["question_zh"] = "中文不应进入标注。"
    result = reconcile_and_validate(_reply(pair), [_candidate()])
    assert result["counts"]["rejected"] == 1
    assert "question_zh" not in result["rejected_pairs"][0]
    assert any(
        finding["code"] == "localized_output_fields_forbidden"
        for finding in result["rejected_pairs"][0]["findings"]
    )


def test_kept_annotation_recursively_contains_no_chinese_metadata() -> None:
    candidate = _candidate()
    candidate["semantic_contract"]["answer_direction_zh"] = "左侧"
    candidate["evidence"]["direction_zh"] = "左侧"
    candidate["metric"]["wording"] = "about/约"
    result = reconcile_and_validate(_reply(_reply_pair()), [candidate])
    assert result["counts"]["kept"] == 1
    serialized = json.dumps(result, ensure_ascii=False)
    assert re.search(r"[\u3400-\u9fff]", serialized) is None
