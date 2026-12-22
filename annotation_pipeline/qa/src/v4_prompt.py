"""Compile the standalone V4 runtime prompt from an auditable copied document."""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import config
from .v4_rules import RulePlan


PROMPT_PATH = Path(
    config.ANNO_ROOT / "prompt" / "prompt-0904" / "prompt-spatial-qa-v4.json"
)
FRACTAL_PROMPT_PATH = Path(
    config.ANNO_ROOT
    / "prompt"
    / "prompt-0904"
    / "prompt-spatial-qa-v4-fractal.json"
)
DROID_PROMPT_PATH = PROMPT_PATH.with_name("prompt-spatial-qa-v4-droid.json")
PROMPT_PATHS = {
    "bridge": PROMPT_PATH,
    "fractal": FRACTAL_PROMPT_PATH,
    "droid": DROID_PROMPT_PATH,
}
PRIVATE_NOTE_SENTINELS = (
    "本条是给你看的注释",
    "请不要喂给模型",
    "重要！！！",
)
CONFLICTING_POLICY_SENTINELS = (
    "TREAT ALL OF THAT AS A PRIOR, NOT A VERDICT",
    "Nothing here has chosen a referent for you",
    "A relation does not have to disambiguate",
    "it does not need to disambiguate",
    "WHERE THE SCENE HOLDS ONLY ONE OBJECT THAT COULD BE OPERATED ON AT ALL",
    "single_part_descriptive_exception",
    "disambiguating | descriptive | locating | region",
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
)
_INTERNAL_ONLY_TERM_REPLACEMENTS = (
    (
        "MASK AUDIT: report merged, split, mislabelled, spurious, or misplaced "
        "numbered masks in faults.",
        "MASK AUDIT: internally note merged, split, mislabelled, spurious, or "
        "misplaced numbered masks while reasoning.",
    ),
    (
        "In that case report the fault and complete the slot",
        "In that case account for the fault internally and complete the slot",
    ),
    (
        "mentally merge them as one object and report a split fault",
        "mentally merge them as one object and treat the split as internal audit context",
    ),
    (
        "action_target_audit.operated_target_ref",
        "the internally audited operated-object identity",
    ),
    ("visual_grounding.endpoint_object_ref", "the internal endpoint-object identity"),
    ("visual_grounding.reference_side", "the internal reference side"),
    ("visual_grounding.relation", "the internal baseline relation"),
    ("action_target_audit", "internal action-target audit"),
    ("object_inventory_complete", "internal inventory-completeness result"),
    ("unnumbered_objects", "internal unnumbered-object inventory"),
    ("uses_unnumbered", "internal unnumbered-object dependencies"),
    ("visual_grounding", "internal visual grounding"),
    ("question_en", "english_qa.question"),
    ("answer_en", "english_qa.answer"),
    ("options_en", "options embedded in english_qa.question"),
    ("correct_option", "the internally supplied correct option"),
    ("rationale_en", "silent internal reasoning"),
    ("refused_reason", "internal rejection decision"),
)


class V4PromptError(ValueError):
    pass


def prompt_path(dataset: str = "bridge") -> Path:
    try:
        return PROMPT_PATHS[str(dataset).strip().lower()]
    except KeyError as exc:
        raise V4PromptError(f"unsupported V4 prompt dataset: {dataset}") from exc


@lru_cache(maxsize=len(PROMPT_PATHS))
def load_document(dataset: str = "bridge") -> dict[str, Any]:
    path = prompt_path(dataset)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise V4PromptError(f"V4 prompt not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise V4PromptError(f"V4 prompt is invalid JSON: {exc}") from exc
    extension = doc.get("v4_extension")
    if not isinstance(extension, dict):
        raise V4PromptError("V4 prompt has no v4_extension")
    required = {
        "inherits",
        "runtime_prompt",
        "system_override",
        "task_families",
        "model_output_schema",
        "output_contract",
        "rejection_policy",
    }
    missing = sorted(required - set(extension))
    if missing:
        raise V4PromptError(f"V4 extension missing keys: {missing}")
    runtime = extension["runtime_prompt"]
    if not isinstance(runtime, dict) or set(runtime) != {"overview", "what_to_annotate"}:
        raise V4PromptError(
            "runtime_prompt must contain exactly overview and what_to_annotate"
        )
    if not all(isinstance(runtime[key], list) and runtime[key] for key in runtime):
        raise V4PromptError("runtime_prompt sections must be non-empty lists")
    expected_categories = {"1.a_relation_simple", "1.b_comparison", "1.c_counting"}
    if set(doc.get("categories") or {}) != expected_categories:
        raise V4PromptError("the copied tuned 1.a/1.b/1.c categories were changed")
    inherits = extension["inherits"]
    if inherits.get("operation_relative_source") != "prompt-0904-manip_qa.json":
        raise V4PromptError(
            "V4 must identify the tuned manipulation prompt used to review 2.1.1"
        )
    if inherits.get("runtime_base_injection") is not False:
        raise V4PromptError("V4 must explicitly disable legacy runtime prompt injection")
    if inherits.get("removed_base_blocks") != ["system.role"]:
        raise V4PromptError("V4 must record removal of the obsolete legacy system.role")
    if "role" in (doc.get("system") or {}) or "role" in (doc.get("order") or []):
        raise V4PromptError("obsolete legacy system.role must not remain in the V4 prompt")
    if inherits.get("retained_base_blocks") or inherits.get(
        "retained_operation_relative_categories"
    ):
        raise V4PromptError("V4 runtime prompt must be standalone, not priority-merged")
    schema_pair = (extension.get("model_output_schema") or {}).get("pairs") or []
    pair_fields = (extension.get("output_contract") or {}).get("pair_fields") or []
    if len(schema_pair) != 1 or list(schema_pair[0]) != pair_fields:
        raise V4PromptError(
            "model_output_schema pair keys and output_contract.pair_fields differ"
        )
    return doc


def prompt_sha256(dataset: str = "bridge") -> str:
    return hashlib.sha256(prompt_path(dataset).read_bytes()).hexdigest()


def _render(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    if isinstance(value, dict):
        lines: list[str] = []
        if value.get("intro"):
            lines.append(str(value["intro"]).strip())
        for key, item in value.items():
            if key == "intro" or key.startswith("_"):
                continue
            if isinstance(item, list):
                lines.extend(str(part) for part in item)
            elif isinstance(item, dict):
                lines.append(f"{key}: {json.dumps(item, ensure_ascii=False)}")
            else:
                lines.append(str(item).strip())
        return "\n".join(lines)
    raise V4PromptError(f"cannot render prompt block {type(value).__name__}")


def _task_extension_text(extension: dict[str, Any]) -> str:
    sections: list[str] = []
    for family, family_doc in extension["task_families"].items():
        parts = [f"TASK FAMILY {family}", str(family_doc.get("definition") or "")]
        for category, category_doc in family_doc.items():
            if category == "definition":
                continue
            if category == "overall_quota":
                parts.append(
                    "CORPUS-LEVEL SOFT QUOTA "
                    + json.dumps(category_doc, ensure_ascii=False)
                )
                continue
            parts.append(f"CATEGORY {category}")
            if category_doc.get("additional_rule"):
                parts.append(str(category_doc["additional_rule"]))
            parts.extend(str(rule) for rule in category_doc.get("rules") or [])
        sections.append("\n".join(parts))
    return "\n\n".join(sections)


def _drop_numbered_rule_blocks(
    items: list[Any], *, blocked_labels: set[str]
) -> list[Any]:
    """Drop complete numbered rules, including their continuation lines.

    The copied 0904 document stores each wrapped line as a separate list item.  A
    line-only filter therefore removes ``A7.`` while leaking all indented A7 text into
    the runtime prompt.  Track the active numbered rule so a replaced legacy policy is
    removed as one semantic block.
    """
    kept: list[Any] = []
    blocked = False
    for item in items:
        match = re.match(r"^([A-Z]\d+)\.\s", str(item).lstrip())
        if match:
            blocked = match.group(1) in blocked_labels
        if not blocked:
            kept.append(item)
    return kept


def _drop_marked_example_blocks(
    items: list[Any], *, blocked_markers: tuple[str, ...]
) -> list[Any]:
    """Drop complete blank-line-delimited examples containing a legacy marker."""
    blocks: list[list[Any]] = []
    current: list[Any] = []
    for item in items:
        if str(item).strip():
            current.append(item)
            continue
        if current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)

    kept_blocks = [
        block
        for block in blocks
        if not any(
            marker.lower() in str(line).lower()
            for marker in blocked_markers
            for line in block
        )
    ]
    flattened: list[Any] = []
    for block in kept_blocks:
        if flattened:
            flattened.append("")
        flattened.extend(block)
    return flattened


def _operation_relative_guide(doc: dict[str, Any]) -> str:
    """Render only the copied 1.a/1.b/1.c visual-selection guide.

    The legacy global role, reference modes, output schema, and direction contract are
    intentionally not rendered because V4 replaces them.  The category-local material
    is different: it contains the detailed set-construction, left/right counting, and
    destination-side examples that were lost when V4 rendered only its short summary.
    Keeping this material inside ``prompt-spatial-qa-v4.json`` makes that one file the
    complete, hashable runtime prompt.
    """
    categories = doc.get("categories") or {}
    sections: list[str] = []
    for name in ("1.a_relation_simple", "1.b_comparison", "1.c_counting"):
        category = categories.get(name) or {}
        system = dict(category.get("system") or {})
        if not isinstance(system, dict):
            raise V4PromptError(f"invalid copied visual guide for {name}")
        if name == "1.a_relation_simple":
            # The copied parent also contained its old relaxed A7/A8 region policy and
            # descriptive examples, plus an obsolete 10 cm landmark preference. V4
            # intentionally replaces those policies, while retaining the useful visual
            # relation guidance and goal-location example.
            system["category_guidance"] = (
                "The simple relative relation is the most basic spatial reference. "
                "Identify the operated object or destination with ONE named relation "
                "to ONE visually adjacent landmark: left of, right of, in front of, "
                "behind, above, on, or in. Adjacency is a scene-level visual judgment, "
                "not a metric threshold: there is NO 10 cm cutoff for 1.a and no "
                "distance is printed. Prefer the closest clear sensible landmark that a "
                "viewer naturally reads as a local neighbor rather than reaching across unrelated parts of the "
                "scene. Counting and comparison belong to 1.c and 1.b. Either the "
                "operated-object side or the placement side may carry the reference "
                "when its bound frame supports it. Every discrete operated-object or "
                "destination reference MUST be uniquely identifying: after removing the "
                "whole tested spatial phrase, at least two real action-compatible "
                "candidates remain (C0 >= 2), and after applying it exactly one remains "
                "(C1 = 1). A relation attached to an already uniquely named referent is "
                "descriptive padding and is forbidden. A continuous destination-location "
                "phrase instead MUST denote one unambiguous final goal region for the "
                "same operated object. A truthful source relation may itself be the "
                "tested spatial phrase: in 'Put the object from the counter into the "
                "sink', form C0 over all independently manipulable objects before "
                "applying 'from the counter'; never prefilter C0 to objects already on "
                "the counter. If that source relation alone gives C1 = 1, use it as the "
                "single operated-object reference and do not append a redundant second "
                "landmark relation. More generally, when one action side contains more "
                "than one spatial constraint, each constraint must be necessary: "
                "removing either one while retaining the others must make that side "
                "non-unique. The unchanged spatial wording for the other action side, "
                "such as 'into the sink', is not a redundant target constraint."
            )
            rules = dict(system.get("category_rules") or {})
            retained_rules = _drop_numbered_rule_blocks(
                list(rules.get("items") or []), blocked_labels={"A4", "A7", "A8"}
            )
            a5_index = next(
                (
                    index
                    for index, item in enumerate(retained_rules)
                    if str(item).lstrip().startswith("A5.")
                ),
                len(retained_rules),
            )
            retained_rules[a5_index:a5_index] = [
                "A4. Use exactly one relation to one landmark in a 1.a referring "
                "expression. If uniqueness requires two conjunctive relations, refuse "
                "the simple slot and use a relation-composition complex slot instead."
            ]
            a2_index = next(
                (
                    index
                    for index, item in enumerate(retained_rules)
                    if str(item).lstrip().startswith("A2.")
                ),
                len(retained_rules),
            )
            rules["items"] = [
                "A1. Choose one visually adjacent local landmark, preferring the closest "
                "clear sensible one. Adjacency has no fixed centimetre cutoff, and a "
                "1.a question never prints a distance."
            ] + retained_rules[a2_index:]
            examples = dict(system.get("category_examples") or {})
            examples["items"] = _drop_marked_example_blocks(
                list(examples.get("items") or []),
                blocked_markers=("`descriptive`", "`region`"),
            )
            system["category_rules"] = rules
            system["category_examples"] = examples
        elif name == "1.c_counting":
            guidance = str(system.get("category_guidance") or "")
            system["category_guidance"] = guidance.replace(
                "Report it in the reply (see the reply\nformat) and then count it",
                "Account for it internally and then count it",
            )
            rules = dict(system.get("category_rules") or {})
            retained_rules = _drop_numbered_rule_blocks(
                list(rules.get("items") or []), blocked_labels={"C5"}
            )
            c6_index = next(
                (
                    index
                    for index, item in enumerate(retained_rules)
                    if str(item).lstrip().startswith("C6.")
                ),
                len(retained_rules),
            )
            retained_rules[c6_index:c6_index] = [
                "C5. Check every supplied ordinal and total against clean RGB. If they "
                "disagree, reject that requested slot internally; do not report a "
                "corrected count or add any response field."
            ]
            rules["items"] = retained_rules
            system["category_rules"] = rules
        sections.append(f"TUNED VISUAL GUIDE {name}\n{_render(system)}")
    return "\n\n".join(sections)


def _english_only_contract(value: Any) -> Any:
    """Remove language-specific helper fields from the model-facing contract.

    The deterministic planner keeps a few ``*_zh`` aliases for compatibility with
    older artifacts.  The V4 annotation call is English-only, so those aliases must
    not invite a localized model response. A separate translation pass may add them
    after validation.
    """
    if isinstance(value, dict):
        return {
            key: _english_only_contract(item)
            for key, item in value.items()
            if not str(key).endswith("_zh")
        }
    if isinstance(value, list):
        return [_english_only_contract(item) for item in value]
    if isinstance(value, str) and re.search(r"[\u3400-\u9fff]", value):
        return None
    return value


def _internalise_obsolete_response_terms(text: str) -> str:
    """Keep old audit concepts as reasoning, never as response fields.

    Several mature semantic rules refer to the names used by the former rich model
    reply.  Renaming those references at render time preserves the rules while making
    the three-field response contract unambiguous.  The source JSON remains an
    auditable history of those rules; only the model-facing vocabulary changes.
    """
    for old, new in _INTERNAL_ONLY_TERM_REPLACEMENTS:
        text = text.replace(old, new)
    return text


_VISUAL_EVIDENCE_DEFAULT_KEYS = {
    "first_pre_action_frame",
    "last_post_action_frame",
    "frame_idx",
    "generation_mode",
    "mask_superset_inventory",
    "mask_superset_inventory_by_time",
    "clean_rgb_is_authoritative",
    "mask_geometry_advisory_only",
    "graph_direction_preselection_forbidden",
    "sam_fault_alone_cannot_refuse_nonmetric_visual_slot",
    "whole_physical_objects_required",
    "attached_parts_forbidden_as_candidates_or_landmarks",
    "destination_reference_requires_visible_destination_action",
    "upstream_operated_target_prior",
}
_VISUAL_CONTRACT_DEFAULT_KEYS = {
    "original_instruction",
    "upstream_action_class_prior",
    "upstream_operated_label_prior",
    "actual_action_authority",
    "original_instruction_is_prior",
    "upstream_operated_target_is_prior",
    "visual_target_correction_allowed",
    "visual_target_correction_scope",
    "metric_target_substitution_forbidden",
    "answer_requirement",
    "constraint_role",
    "generation_mode",
    "spatial_judgment_source",
    "candidate_scope_policy",
    "unique_leaf_label_forbidden_in_question",
    "reference_mode_policy",
    "strict_uniqueness_policy",
    "nonreferenced_action_role_must_remain_explicit_and_unambiguous",
    "temporal_reference_policy",
    "destination_relation_source",
    "pre_action_geometry_forbidden_for_destination_relation",
    "cross_slot_destination_baseline_policy",
    "internal_clean_rgb_reasoning_required",
    "sam_role_for_nonmetric_visual_judgment",
    "sam_fault_alone_cannot_refuse_nonmetric_visual_slot",
    "whole_physical_objects_required",
    "attached_parts_forbidden_as_candidates_or_landmarks",
    "destination_reference_requires_visible_destination_action",
}


def _drop_empty(value: Any) -> Any:
    """Recursively remove null/empty transport fields from model-only JSON."""
    if isinstance(value, dict):
        compact = {
            key: _drop_empty(item)
            for key, item in value.items()
            if item is not None and item != [] and item != {}
        }
        return {key: item for key, item in compact.items() if item not in (None, [], {})}
    if isinstance(value, list):
        return [_drop_empty(item) for item in value]
    return value


_GENERIC_LABEL_HEADS = frozenset({"object", "thing", "item", "shape", "piece"})


def _numbered_object_for_model(row: dict[str, Any]) -> dict[str, Any]:
    """Expose a tag/name pointer without leaking an upstream action-role verdict.

    In episodes with identity drift, a ``manipulated_object`` role is a much stronger
    language-model anchor than the surrounding warning that it is merely a prior.  The
    numbered mask is still useful for connecting the legend to RGB and metric slots,
    but the temporal RGB audit must establish which physical object was manipulated.
    """
    item = {
        key: value
        for key, value in row.items()
        if key not in {"colour", "label", "role"}
    }
    label = str(row.get("label") or "").strip()
    if label:
        item["upstream_label_prior"] = label
        words = re.findall(r"[a-z]+", label.lower())
        if words and words[-1] in _GENERIC_LABEL_HEADS:
            item["label_status"] = "generic_unresolved"
            item["label_policy"] = (
                "never copy into 2.2 or use as a named landmark; recover a specific class "
                "only when clean RGB makes it unmistakable, otherwise avoid the entity"
            )
    return item


def _metric_target_gate_for_model(row: Any) -> dict[str, Any]:
    """Keep gate/quality context while withholding its action-identity anchor."""
    if not isinstance(row, dict):
        return {}
    item = {key: value for key, value in row.items() if key != "instance_id"}
    item["scope"] = (
        "metric candidate availability only; never identifies the operated object "
        "for model_visual_relative slots"
    )
    return item


# These are estimates in a metric/robot frame, not answers in the RGB camera frame.
# Keep the numeric endpoints and measurements separate from any proposed semantics.
_COMPUTED_DIRECTION_KEYS = frozenset({
    "relation_code", "relation_en", "relation_zh", "direction_code",
    "answer_direction_code", "answer_direction_en", "answer_direction_zh",
    "target_side", "premise_1_direction", "premise_2_direction",
    "composed_answer_direction", "composed_target_direction",
    "signed_lateral_m", "signed_lateral_m_after_rotation",
    "target_signed_lateral_m", "other_signed_lateral_m",
    "projected_separation_m_after_rotation", "camera_rotation_trusted", "R_cb",
    "same_direction_competitor_ids", "matching_candidate_ids", "strikeout_test",
})


def _candidate_for_model(candidate: dict[str, Any]) -> dict[str, Any]:
    """Keep slot-specific facts while removing repeated global visual policy.

    The full RulePlan remains in the stored pipeline artifact and validator.  The model
    does not benefit from receiving the same open-world/SAM/frame rules thirteen times,
    so visual candidates inherit those rules once from the system prompt and carry only
    their own target prior, frames, requested subtype, and special constraints here.
    Metric endpoints/values remain fixed. Computed directions and transform answers
    are explicitly advisory; do not also send a prose goal demanding that answer.
    """
    row = dict(_english_only_contract(candidate))
    row.pop("semantic_checksum", None)
    row.pop("taxonomy", None)
    contract = dict(row.get("semantic_contract") or {})
    evidence = dict(row.get("evidence") or {})
    generation_mode = contract.get("generation_mode") or evidence.get("generation_mode")
    if generation_mode == "model_visual_relative":
        # This is a request for the vision model to solve, not a failed grounded
        # candidate.  With no pre-bound objects its numeric confidence is merely an
        # empty-planner sentinel, which would misleadingly encourage refusal.
        row["generation_mode"] = "model_visual_relative"
        row.pop("confidence", None)
        for key in _VISUAL_EVIDENCE_DEFAULT_KEYS:
            evidence.pop(key, None)
        for key in _VISUAL_CONTRACT_DEFAULT_KEYS:
            contract.pop(key, None)
    elif (
        row.get("category") == "complex_spatial_reasoning"
        or any(key in contract for key in (
            "relation_code", "answer_direction_code", "target_side",
        ))
    ):
        prior = {}
        for name, block in (("evidence", evidence), ("semantic_contract", contract)):
            values = {
                key: block.pop(key) for key in tuple(block)
                if key in _COMPUTED_DIRECTION_KEYS
            }
            if values:
                prior[name] = values
        # Legacy per-slot prose often literally orders GPT to emit the calculated
        # direction. The active system's subtype templates now supply the task;
        # retaining that prose, even labelled as a prior, would re-anchor the answer.
        contract.pop("instruction_goal", None)
        contract.pop("question_goal", None)
        row.pop("rationale_facts", None)
        row["computed_direction_prior"] = prior
        contract["spatial_judgment_source"] = "clean_rgb_gpt"
        contract["computed_directions_are_priors"] = True
        if row.get("subtype") in {
            "direction_plus_metric_reference", "destination_direction_plus_metric",
            "direction_plus_distance",
        }:
            # Removing an old forced-direction sentence must not also remove the
            # order of the relation. A-B and B-A share a distance, but not a side.
            contract["rgb_direction_roles"] = {
                "subject_instance_ids": row.get("resolved_instance_ids"),
                "reference_instance_ids": row.get("landmark_instance_ids"),
                "relation_order": "subject relative to reference, never the reverse",
                "distance_endpoints": "subject center to reference center",
            }
            frames = (row.get("frame_refs") or {}).get("frames") or []
            destination = row["subtype"] == "destination_direction_plus_metric"
            contract["rgb_direction_roles"]["observation_frame"] = (
                frames[-1 if destination else 0] if frames else None
            )
            if destination:
                contract["instruction_goal"] = (
                    "This is a FINAL destination-location reference, not a selector of an "
                    "object in F0. Name the operated object directly. Locate where its center "
                    "will be placed relative to the landmark's center, using the supplied "
                    "FINAL-frame distance and the RGB-confirmed final direction. Preserve the "
                    "audited original destination/action; resolve that same goal in the answer. "
                    "Never apply this distance to an object's initial position."
                )
            elif row["subtype"] == "direction_plus_metric_reference":
                contract["instruction_goal"] = (
                    "Select the operated object at F0 by its center's supplied distance and "
                    "RGB-confirmed direction relative to the landmark's center. Keep the "
                    "audited action and destination; the answer resolves the operated object."
                )
            else:
                contract["question_goal"] = (
                    "Ask where the supplied subject is relative to the reference and their "
                    "approximate center-to-center distance. Keep the subject/reference order "
                    "in the answer; confirm or correct the direction from bound clean RGB."
                )
    row["evidence"] = evidence
    row["semantic_contract"] = contract
    return _drop_empty(row)


def render_system(dataset: str = "bridge") -> str:
    """One standalone prompt spanning both task families and every V4 subtype.

    The copied 0904 parent remains in the JSON for provenance and exact diffing, but
    none of its runtime blocks are injected.  V4 cannot safely resolve contradictory
    policies with a trailing "override wins" sentence.
    """
    doc = load_document(dataset)
    extension = doc["v4_extension"]
    # Keep the runtime prompt in the same four-part order a human annotator would
    # expect.  In particular, the copied 0904 visual guide and the V4 task additions
    # are one annotation specification, rather than two competing prompt layers.
    runtime = extension.get("runtime_prompt")
    if not isinstance(runtime, dict):
        raise V4PromptError("V4 extension has no compact runtime_prompt")
    blocks = [
        "1. OVERVIEW",
        _render(runtime.get("overview") or []),
        "2. WHAT TO ANNOTATE",
        _render(runtime.get("what_to_annotate") or []),
        "3. RETURN FORMAT",
        "\n\n".join(
            (
                json.dumps(
                    extension["model_output_schema"],
                    indent=2,
                    ensure_ascii=False,
                ),
                _render(extension["output_contract"]),
            )
        ),
        "4. WHEN TO REJECT",
        _render(extension["rejection_policy"]),
    ]
    text = _internalise_obsolete_response_terms(
        "\n\n".join(block for block in blocks if block)
    )
    for sentinel in PRIVATE_NOTE_SENTINELS:
        if sentinel in text:
            raise V4PromptError(f"private note leaked into system prompt: {sentinel}")
    for sentinel in CONFLICTING_POLICY_SENTINELS:
        if sentinel.lower() in text.lower():
            raise V4PromptError(
                f"conflicting legacy policy leaked into system prompt: {sentinel}"
            )
    return text


def model_task_order(dataset: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order requests, never objects; do not mutate contracts or the RulePlan."""
    if dataset == "bridge":
        return sorted(candidates, key=lambda row: "counting" not in row.get("subtype", ""))
    if dataset == "droid":
        return sorted(candidates, key=lambda row: bool((row.get("semantic_contract") or {}).get("reserve_only")))
    return list(candidates)


def render_user(plan: RulePlan, visual_manifest: dict[str, Any]) -> str:
    """Episode facts and rule-selected contracts, without hidden policy prose."""
    candidates = [_candidate_for_model(row) for row in model_task_order(plan.ref.dataset, plan.candidates)]
    payload = {
        "schema": "spatial_qa_v4_model_input_v2",
        "dataset": plan.ref.dataset,
        "episode_idx": plan.ref.episode_idx,
        "frame_indexing": "zero_based",
        "original_instruction": plan.context.get("original_instruction"),
        "upstream_action_class_prior": plan.context.get("action_class"),
        "metric_coordinate_frame": {
            "definition": plan.context.get("coordinate_frame"),
            "scope": (
                "coordinates for supplied center-to-center metric measurements only; "
                "not the authority for RGB directions or hypothetical camera turns"
            ),
        },
        "metric_calibration": plan.context.get("metric_calibration"),
        "metric_geometry_usable": plan.context.get("metric_geometry_usable"),
        "upstream_metric_target_gate_prior": _metric_target_gate_for_model(
            plan.context.get("operated_target_pre_action_audit")
        ),
        "object_inventory_prior": plan.context.get("object_inventory_prior"),
        "visual_evidence": {
            "authority": "whole_objects_in_clean_rgb",
            "numbered_masks": (
                "imperfect per-frame tag/metric priors; never a closed or simultaneous "
                "physical-object inventory"
            ),
            "temporal_tag_identity": (
                "legend rows are the union across attached frames; the same physical object "
                "may disappear, change tag, or receive another upstream ID across rows. For a "
                "frame-bound relation or count, use only whole objects in that clean RGB frame, "
                "track cross-frame identity visually, and count each physical object once"
            ),
            "action_role_labels": (
                "intentionally omitted; derive the one operated object and all action "
                "roles from the clean RGB temporal sequence"
            ),
            "numbering_scope": visual_manifest.get("numbering_scope"),
            "numbered_objects": [
                _numbered_object_for_model(row)
                for row in (visual_manifest.get("numbering") or [])
            ],
            "possible_duplicate_or_nested_mask_groups": visual_manifest.get(
                "possible_duplicate_or_nested_mask_groups"
            ) or [],
        },
        "visible_tags_by_frame": visual_manifest.get("visible_tags_by_frame"),
        "temporal_roles": visual_manifest.get("temporal_roles"),
        "attached_image": "paired_storyboard.jpg",
        "candidate_count": len(plan.candidates),
        "candidates": candidates,
    }
    if plan.ref.dataset == "droid":
        from .v4_droid_policy import DIRECTION_FRAME, FRAME_DESCRIPTION

        source = (visual_manifest.get("source") or {}).get("multiview") or {}
        mapping = source.get("frame_mapping") or {}
        payload["multiview_evidence"] = {
            "layout": visual_manifest.get("layout"),
            "direction_reference_frame": DIRECTION_FRAME,
            "frame_description": FRAME_DESCRIPTION,
            "display_reference_camera": source.get("primary_camera"),
            "view_assignment": {key: (source.get("view_assignment") or {}).get(key) for key in
                                ("left_view", "right_view", "wrist_view", "camera_order", "side_reference_frame")},
            "upstream_annotation_camera": source.get("annotation_primary_camera"),
            "camera_roles": {camera: row.get("role") for camera, row in source.get("videos", {}).items()},
            "annotation_fps": mapping.get("annotation_fps"),
            "original_video_fps": mapping.get("source_fps"),
            "visible_tags_by_camera_and_frame": visual_manifest.get("visible_tags_by_camera_and_frame"),
            "possible_mask_alias_groups_by_camera": visual_manifest.get("possible_mask_alias_groups_by_camera"),
            "frame_number_contract": "QA uses F (5 Hz annotation), not S (original 15 Hz video).",
        }
        payload["metric_coordinate_frame"]["scope"] = (
            "Calibrated robot-base coordinates, not image coordinates. They may support "
            "robot-frame orientation and center-to-center distance after RGB identity review; "
            "SAM-derived directions are fallible priors and must be checked jointly in all RGB views."
        )
    text = json.dumps(_drop_empty(payload), indent=2, ensure_ascii=False)
    for sentinel in PRIVATE_NOTE_SENTINELS:
        if sentinel in text:
            raise V4PromptError(f"private note leaked into user prompt: {sentinel}")
    return text
