"""Reply reconciliation and optional strict diagnostics for spatial-QA V4.

Production ``audit_only`` mode trusts the multimodal model's completed/refused decision
and only aligns returned rows with requested slots.  The legacy deterministic semantic
checks remain available behind ``strict_validation=True`` for developer diagnostics;
they are not part of the default annotation path.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any, Iterable

from .v4_rules import _camera_relation_after_turn


ERROR = "error"
WARN = "warning"
_NA = re.compile(r"(?:\bN\s*/?\s*A\b|not available|无法判断|不可用|未知)", re.I)
_LATIN = re.compile(r"[A-Za-z]")
_CJK = re.compile(r"[\u3400-\u9fff]")
_RAW_ID = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+_\d{2,}\b", re.I)
_RAW_TAG = re.compile(
    r"(?:\b(?:mask|tag|instance|object)\s*[#(]?\s*\d+\)?\b|(?:掩码|标签|实例|物体)\s*\d+)",
    re.I,
)
_NUMBER_CM_EN = re.compile(r"(\d+(?:\.\d+)?)\s*(?:cm\b|centimet(?:er|re)s?\b)", re.I)
_NUMBER_CM_ZH = re.compile(r"(\d+(?:\.\d+)?)\s*(?:cm|厘米|公分)", re.I)
_EMBEDDED_OPTIONS = re.compile(
    r"\s+Options:\s*"
    r"A\.\s*(.*?)\s+"
    r"B\.\s*(.*?)\s+"
    r"C\.\s*(.*?)\s+"
    r"D\.\s*(.*?)\s*$",
    re.I | re.S,
)

_DIRECTION_TERMS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "front": (("front", "forward", "ahead"), ("前",)),
    "behind": (("behind", "rear", "back", "backward"), ("后",)),
    "left": (("left",), ("左",)),
    "right": (("right",), ("右",)),
    "above": (("above", "over", "top", "upward", "lift", "raise"), ("上",)),
    "below": (("below", "under", "bottom", "downward", "lower"), ("下",)),
    "inside": (("inside", "in the"), ("里面", "内部", "内", "中")),
}

_FAULT_KINDS = frozenset(
    {"merged", "split", "mislabelled", "spurious", "misplaced", "partial"}
)
_BLOCKING_FAULT_KINDS = _FAULT_KINDS - {"partial"}
_ACTION_TARGET_STATUSES = frozenset(
    {"consistent", "corrected", "mismatch", "uncertain"}
)
_UNNUMBERED_CONFIDENCES = frozenset({"sure", "unsure"})
_VISUAL_GENERATION_MODE = "model_visual_relative"
_VISUAL_SUBCATEGORIES = frozenset(
    {"1.a_relation_simple", "1.b_comparison", "1.c_counting", "camera_rotation"}
)
_SIMPLE_VISUAL_RELATIONS = frozenset(
    {
        "left", "right", "front", "behind",
        "front-left", "front-right", "behind-left", "behind-right",
        "above", "below", "inside", "on",
    }
)
_COMPARISON_VISUAL_RELATIONS = frozenset(
    {"nearest", "farthest", "nearer", "farther"}
)
_COUNT_DIRECTIONS = frozenset(
    {
        "from left to right",
        "from right to left",
        "from nearest to farthest",
        "from farthest to nearest",
        "from top to bottom",
        "from bottom to top",
    }
)
_ACTION_FORMS = {
    "close": "close", "closed": "close", "closes": "close", "closing": "close",
    "drop": "drop", "dropped": "drop", "dropping": "drop",
    "fold": "fold", "folded": "fold", "folding": "fold",
    "insert": "insert", "inserted": "insert", "inserting": "insert",
    "lift": "lift", "lifted": "lift", "lifting": "lift",
    "move": "move", "moved": "move", "moves": "move", "moving": "move",
    "open": "open", "opened": "open", "opens": "open", "opening": "open",
    "pick": "pick", "picked": "pick", "picking": "pick",
    "place": "place", "placed": "place", "places": "place", "placing": "place",
    "pull": "pull", "pulled": "pull", "pulling": "pull",
    "push": "push", "pushed": "push", "pushing": "push",
    "put": "put", "puts": "put", "putting": "put",
    "reach": "reach", "reached": "reach", "reaches": "reach", "reaching": "reach",
    "remove": "remove", "removed": "remove", "removing": "remove",
    "set": "set", "setting": "set",
    "shift": "shift", "shifted": "shift", "shifting": "shift",
    "slide": "slide", "slid": "slide", "sliding": "slide",
    "take": "take", "takes": "take", "taking": "take", "took": "take",
    "transfer": "transfer", "transferred": "transfer", "transferring": "transfer",
}


def _finding(code: str, detail: str = "", severity: str = ERROR) -> dict[str, str]:
    return {"code": code, "severity": severity, "detail": detail}


def _as_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _same_string_list(value: Any, expected: Iterable[str]) -> bool:
    return isinstance(value, list) and [str(item) for item in value] == list(expected)


def _sentence_count(text: str, *, chinese: bool = False) -> int:
    pattern = r"[。！？]+" if chinese else r"[.!?]+(?:\s|$)"
    return len(re.findall(pattern, text.strip())) or (1 if text.strip() else 0)


def _direction_present(code: str, english: str) -> bool:
    components = code.split("-")
    for component in components:
        terms = _DIRECTION_TERMS.get(component)
        if not terms:
            continue
        if not any(term in english.lower() for term in terms[0]):
            return False
    return True


def _action_lemmas(text: str) -> set[str]:
    return {
        _ACTION_FORMS[token]
        for token in re.findall(r"[a-z]+", text.lower())
        if token in _ACTION_FORMS
    }


def _original_binds_relation_to_label(
    original: str, relation: str, label: str
) -> bool:
    relation_phrases = {
        "on": ("on", "onto", "upon"),
        "inside": ("in", "into", "inside"),
        "left": ("left of", "left side of"),
        "right": ("right of", "right side of"),
        "front": ("in front of", "front of"),
        "behind": ("behind", "in back of"),
        "above": ("above", "over"),
        "below": ("below", "under"),
    }
    phrases = relation_phrases.get(relation, ())
    lowered = original.lower()
    label_pattern = re.escape(label.lower()).replace(r"\ ", r"\s+")
    return any(
        re.search(
            rf"\b{re.escape(phrase)}\s+(?:the\s+)?{label_pattern}\b",
            lowered,
        )
        for phrase in phrases
    )


def _label_present(label: str, text: str) -> bool:
    """Accept harmless adjective inflection without weakening label identity.

    Labels come from deterministic scene-graph names (for example, ``blue handle
    utensil``), while fluent text may hyphenate or inflect the modifier (``blue-
    handled utensil``).  Require the same ordered token sequence and only permit
    the narrow ``-d``/``-ed`` adjective variants.
    """
    expected = re.findall(r"[a-z0-9]+", label.lower())
    actual = re.findall(r"[a-z0-9]+", text.lower())
    if not expected:
        return False
    def forms(word: str) -> set[str]:
        result = {word}
        if word.endswith("ies") and len(word) > 4:
            result.add(word[:-3] + "y")
        if word.endswith("es") and len(word) > 4:
            result.add(word[:-2])
        if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
            result.add(word[:-1])
        return result

    for start in range(len(actual) - len(expected) + 1):
        window = actual[start:start + len(expected)]
        if all(
            bool(
                forms(want) & forms(got)
                or got in {want + ("d" if want.endswith("e") else "ed")}
            )
            for want, got in zip(expected, window)
        ):
            return True
    # Upstream labels are sometimes cluster-like ("dark brown bananas") while a
    # resolved action naturally names one member ("the lower dark banana"). Accept a
    # matching head noun plus at least one matching modifier; do not accept a bare head
    # when the supplied label carries discriminating colour/material information.
    head_forms = forms(expected[-1])
    if not any(head_forms & forms(token) for token in actual):
        return False
    if len(expected) == 1:
        return True
    modifier_forms = set().union(*(forms(token) for token in expected[:-1]))
    return any(modifier_forms & forms(token) for token in actual)


def _label_head(label: str) -> str:
    words = re.findall(r"[a-z0-9]+", label.lower())
    if not words:
        return ""
    word = words[-1]
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 4:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _metric_values(text: str, *, chinese: bool) -> list[float]:
    pattern = _NUMBER_CM_ZH if chinese else _NUMBER_CM_EN
    return [float(match.group(1)) for match in pattern.finditer(text)]


def _metric_present(expected_cm: float, text: str, *, chinese: bool) -> bool:
    return any(abs(value - expected_cm) <= max(1.0, 0.05 * expected_cm) for value in _metric_values(text, chinese=chinese))


def _option_letters(options: list[Any]) -> list[str]:
    letters: list[str] = []
    for value in options:
        match = re.match(r"\s*([A-D])[.):]\s*", str(value), re.I)
        letters.append(match.group(1).upper() if match else "")
    return letters


def _frame_prefix(candidate: dict[str, Any]) -> str:
    refs = candidate.get("frame_refs") or {}
    frames = refs.get("frames") or []
    if refs.get("kind") == "range" and len(frames) == 2:
        return f"[Frame {frames[0]} -> Frame {frames[1]}]"
    frame = frames[0] if frames else 0
    return f"[Frame {frame}]"


def _english_only_metadata(value: Any) -> Any:
    """Strip legacy localized aliases from final annotation records."""
    if isinstance(value, dict):
        return {
            key: _english_only_metadata(item)
            for key, item in value.items()
            if not str(key).endswith("_zh")
        }
    if isinstance(value, list):
        return [_english_only_metadata(item) for item in value]
    if isinstance(value, str) and _CJK.search(value):
        return None
    return value


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _english_output_text(value: Any) -> str | None:
    text = _as_text(value)
    return text if text and not _CJK.search(text) else None


def _english_output_list(value: Any) -> list[str]:
    return [
        text
        for item in _as_list(value)
        if (text := _english_output_text(item)) is not None
    ]


def _split_embedded_options(question: str) -> tuple[str, list[str]]:
    """Recover the legacy option array from a compact English-QA question.

    The model-facing response deliberately has only ``task_type``, ``english_qa``,
    and ``accepted``.  Multiple-choice options therefore travel as part of the
    question text.  Delivery records retain the established ``options_en`` shape so
    PDF generation and downstream readers do not need to change.
    """
    match = _EMBEDDED_OPTIONS.search(question)
    if not match:
        return question.strip(), []
    options = [
        f"{letter}. {text.strip()}"
        for letter, text in zip("ABCD", match.groups())
    ]
    return question[: match.start()].strip(), options


def _normalise_compact_pair(
    value: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    """Adapt the three-field model reply to the stable delivery representation.

    This is structural materialisation only.  It neither second-guesses the model's
    visual decision nor runs the optional semantic validator.  Legacy rich replies
    remain accepted unchanged so existing call artifacts can still be re-audited.
    """
    if "task_type" not in value:
        return value

    slot_id = str(value.get("task_type") or "").strip()
    accepted = value.get("accepted")
    compact: dict[str, Any] = {
        "slot_id": slot_id,
        "semantic_checksum": candidate.get("semantic_checksum"),
    }
    if accepted is False:
        compact["refused_reason"] = "model_refused"
        return compact
    if accepted is not True:
        compact["refused_reason"] = "malformed_compact_response"
        return compact

    qa = value.get("english_qa")
    if not isinstance(qa, dict):
        compact["refused_reason"] = "malformed_compact_response"
        return compact
    question = _english_output_text(qa.get("question"))
    answer = _english_output_text(qa.get("answer"))
    if not question or not answer:
        compact["refused_reason"] = "malformed_compact_response"
        return compact

    question, options = _split_embedded_options(question)
    compact.update(
        {
            "question_en": question,
            "answer_en": answer,
            "options_en": options,
            "correct_option": (
                answer.upper()
                if options and re.fullmatch(r"[A-D]", answer, re.I)
                else None
            ),
            "rationale_en": None,
            "refused_reason": None,
        }
    )
    return compact


def _authoritative_pair(candidate: dict[str, Any], model_pair: dict[str, Any] | None) -> dict[str, Any]:
    model_pair = model_pair or {}
    return {
        "slot_id": candidate["slot_id"],
        "semantic_checksum": candidate["semantic_checksum"],
        "task_family": candidate["task_family"],
        "category": candidate["category"],
        "subtype": candidate["subtype"],
        "taxonomy": _english_only_metadata(candidate.get("taxonomy") or {}),
        "generation_mode": (candidate.get("semantic_contract") or {}).get(
            "generation_mode", "deterministic"
        ),
        "question_format": candidate["question_format"],
        "frame_refs": candidate["frame_refs"],
        "resolved_instance_ids": candidate["resolved_instance_ids"],
        "landmark_instance_ids": candidate["landmark_instance_ids"],
        "resolved_labels": candidate["resolved_labels"],
        "landmark_labels": candidate["landmark_labels"],
        "metric": _english_only_metadata(candidate.get("metric")),
        "confidence": candidate.get("confidence"),
        "evidence": _english_only_metadata(candidate.get("evidence") or {}),
        "semantic_contract": _english_only_metadata(
            candidate.get("semantic_contract") or {}
        ),
        "reference_mode": model_pair.get("reference_mode"),
        "disambiguation": _english_output_text(model_pair.get("disambiguation")),
        "uses_unnumbered": _string_list(model_pair.get("uses_unnumbered")),
        "question_en": _english_output_text(model_pair.get("question_en")),
        "answer_en": _english_output_text(model_pair.get("answer_en")),
        "options_en": _english_output_list(model_pair.get("options_en")),
        "correct_option": model_pair.get("correct_option"),
        "rationale_en": _english_output_text(model_pair.get("rationale_en")),
        "visual_grounding": None,
        "realized_semantic_checksum": None,
        "refused_reason": _english_output_text(model_pair.get("refused_reason")),
        "findings": [],
    }


def _audit_as_reported(reply: dict[str, Any]) -> dict[str, Any]:
    """Retain the model's visual audit without judging or rewriting its claims.

    Production relies on the multimodal model's own visual refusal.  The local
    validator is deliberately not a second visual reasoner: in default audit-only
    mode these fields are copied for later inspection and never gate a QA pair.
    """
    return {
        "object_inventory_complete": copy.deepcopy(
            reply.get("object_inventory_complete")
        ),
        "action_target_audit": copy.deepcopy(reply.get("action_target_audit")),
        "faults": copy.deepcopy(reply.get("faults"))
        if isinstance(reply.get("faults"), list)
        else [],
        "unnumbered_objects": copy.deepcopy(reply.get("unnumbered_objects"))
        if isinstance(reply.get("unnumbered_objects"), list)
        else [],
        "audit_findings": [],
        "episode_notes": copy.deepcopy(reply.get("episode_notes")),
    }


def _labels_for_instance_ids(
    instance_ids: list[str],
    candidate: dict[str, Any],
    visual_manifest: dict[str, Any] | None,
    audit: dict[str, Any] | None = None,
) -> list[str]:
    """Materialise labels for model-selected IDs without validating the selection."""
    labels: dict[str, str] = {}
    for id_field, label_field in (
        ("resolved_instance_ids", "resolved_labels"),
        ("landmark_instance_ids", "landmark_labels"),
    ):
        for instance_id, label in zip(
            candidate.get(id_field) or [], candidate.get(label_field) or []
        ):
            labels[str(instance_id)] = str(label)
    if isinstance(visual_manifest, dict):
        for row in visual_manifest.get("numbering") or []:
            if not isinstance(row, dict):
                continue
            instance_id = str(row.get("instance_id") or "").strip()
            label = str(row.get("label") or "").strip()
            if instance_id and label:
                labels[instance_id] = label
    if isinstance(audit, dict):
        for row in audit.get("unnumbered_objects") or []:
            if not isinstance(row, dict):
                continue
            ref = str(row.get("ref") or "").strip().upper()
            label = str(row.get("label") or "").strip()
            if re.fullmatch(r"[A-Z]", ref) and label:
                labels[f"unnumbered:{ref}"] = label
    return [labels.get(instance_id, instance_id) for instance_id in instance_ids]


def _model_accepted_pair(
    candidate: dict[str, Any],
    model_pair: dict[str, Any],
    visual_manifest: dict[str, Any] | None,
    audit: dict[str, Any],
) -> dict[str, Any]:
    """Build the delivery record from model output with no semantic post-check.

    Candidate metadata still identifies the requested slot.  Every model-owned
    answer field, selected instance ID, and visual-grounding claim is preserved.
    This is intentionally a materialisation step, not a correctness validator.
    """
    output = _authoritative_pair(candidate, model_pair)
    for field in (
        "reference_mode",
        "disambiguation",
        "uses_unnumbered",
        "question_en",
        "answer_en",
        "options_en",
        "correct_option",
        "rationale_en",
        "visual_grounding",
    ):
        output[field] = copy.deepcopy(model_pair.get(field))

    for id_field, label_field in (
        ("resolved_instance_ids", "resolved_labels"),
        ("landmark_instance_ids", "landmark_labels"),
    ):
        model_ids = model_pair.get(id_field)
        if isinstance(model_ids, list):
            ids = [str(value) for value in model_ids]
            output[id_field] = ids
            output[label_field] = _labels_for_instance_ids(
                ids, candidate, visual_manifest, audit
            )

    output["realized_semantic_checksum"] = copy.deepcopy(
        model_pair.get("semantic_checksum")
    )
    output["refused_reason"] = None
    output["findings"] = []
    output["validation_disposition"] = "audit_only_model_accepted"
    return output


def _normalise_visual_audit(reply: dict[str, Any]) -> dict[str, Any]:
    """Validate and retain the model's episode-level open-world visual audit."""
    findings: list[dict[str, str]] = []

    inventory_complete = reply.get("object_inventory_complete")
    if not isinstance(inventory_complete, bool):
        findings.append(_finding("object_inventory_audit_missing"))
        inventory_complete = None

    raw_action = reply.get("action_target_audit")
    if not isinstance(raw_action, dict):
        findings.append(_finding("action_target_audit_missing"))
        action = {"status": None, "detail": None}
    else:
        status = str(raw_action.get("status") or "").strip().lower()
        detail = _as_text(raw_action.get("detail"))
        if status not in _ACTION_TARGET_STATUSES:
            findings.append(_finding("invalid_action_target_status", status))
            status = None
        if not detail:
            findings.append(_finding("action_target_detail_missing"))
        elif _CJK.search(detail):
            findings.append(_finding("chinese_text_forbidden", "action_target_audit.detail"))
            detail = "Non-English action-target detail omitted."
        elif len(detail.split()) > 30:
            findings.append(_finding("action_target_detail_too_long"))
        action = {
            "status": status,
            "upstream_target_ref": _normalise_object_ref(
                raw_action.get("upstream_target_ref")
            ),
            "operated_target_ref": _normalise_object_ref(
                raw_action.get("operated_target_ref")
            ),
            "operated_target_label": _as_text(
                raw_action.get("operated_target_label")
            ) or None,
            "detail": detail or None,
        }

    raw_faults = reply.get("faults")
    if not isinstance(raw_faults, list):
        findings.append(_finding("faults_array_missing"))
        raw_faults = []
    faults: list[dict[str, Any]] = []
    for index, value in enumerate(raw_faults):
        if not isinstance(value, dict):
            findings.append(_finding("invalid_fault_entry", str(index), WARN))
            continue
        numbers: list[int] = []
        for raw_number in _as_list(value.get("numbers")):
            try:
                number = int(raw_number)
            except (TypeError, ValueError):
                continue
            if number > 0 and number not in numbers:
                numbers.append(number)
        kind = str(value.get("kind") or "").strip().lower()
        resolvable = value.get("resolvable")
        detail = _as_text(value.get("detail"))
        if not numbers or kind not in _FAULT_KINDS or not detail:
            findings.append(_finding("invalid_fault_entry", str(index), WARN))
            continue
        if _CJK.search(detail):
            findings.append(_finding("chinese_text_forbidden", f"faults[{index}].detail"))
            continue
        if not isinstance(resolvable, bool):
            findings.append(_finding("fault_resolvability_missing", str(index), WARN))
            # Backward-compatible conservative default for stored replies. Partial
            # masks were already explicitly non-blocking before this field existed.
            resolvable = kind == "partial"
        faults.append({
            "numbers": numbers,
            "kind": kind,
            "resolvable": resolvable,
            "detail": detail,
        })

    raw_unnumbered = reply.get("unnumbered_objects")
    if not isinstance(raw_unnumbered, list):
        findings.append(_finding("unnumbered_objects_array_missing"))
        raw_unnumbered = []
    unnumbered: list[dict[str, Any]] = []
    seen_refs: set[str] = set()
    for index, value in enumerate(raw_unnumbered):
        if not isinstance(value, dict):
            findings.append(_finding("invalid_unnumbered_object", str(index), WARN))
            continue
        ref = str(value.get("ref") or "").strip().upper()
        label = _as_text(value.get("label"))
        where = _as_text(value.get("where"))
        confidence = str(value.get("confidence") or "").strip().lower()
        if (
            not re.fullmatch(r"[A-Z]", ref)
            or ref in seen_refs
            or not label
            or not where
            or confidence not in _UNNUMBERED_CONFIDENCES
        ):
            findings.append(_finding("invalid_unnumbered_object", str(index), WARN))
            continue
        if _CJK.search(label) or _CJK.search(where):
            findings.append(_finding("chinese_text_forbidden", f"unnumbered_objects[{index}]"))
            continue
        seen_refs.add(ref)
        unnumbered.append({
            "ref": ref,
            "label": label,
            "where": where,
            "confidence": confidence,
        })

    if inventory_complete is False and not unnumbered:
        findings.append(_finding("inventory_incomplete_without_objects"))

    notes = _as_text(reply.get("episode_notes"))
    if notes and _CJK.search(notes):
        findings.append(_finding("chinese_text_forbidden", "episode_notes"))
        notes = ""

    return {
        "object_inventory_complete": inventory_complete,
        "action_target_audit": action,
        "faults": faults,
        "unnumbered_objects": unnumbered,
        "audit_findings": findings,
        "episode_notes": notes or None,
    }


def _blocking_fault_instance_ids(
    faults: list[dict[str, Any]],
    visual_manifest: dict[str, Any] | None,
    *,
    allow_resolvable_visual_faults: bool = False,
) -> set[str]:
    if not isinstance(visual_manifest, dict):
        return set()
    tag_to_id = {
        int(row["tag"]): str(row["instance_id"])
        for row in visual_manifest.get("numbering") or []
        if isinstance(row, dict) and row.get("tag") is not None and row.get("instance_id")
    }
    return {
        tag_to_id[number]
        for fault in faults
        if fault.get("kind") in _BLOCKING_FAULT_KINDS
        and not (
            allow_resolvable_visual_faults
            # The clean RGB storyboard can repair identity-only defects for
            # non-metric visual slots.  A misplaced or spurious mask has no
            # trustworthy spatial anchor, so it remains blocking even when a
            # model incorrectly marks it resolvable.  Deterministic/metric
            # slots never enable this exception.
            and fault.get("kind") in {"mislabelled", "merged", "split"}
            and fault.get("resolvable") is True
        )
        for number in fault.get("numbers") or []
        if number in tag_to_id
    }


def _candidate_dependency_ids(candidate: dict[str, Any]) -> set[str]:
    """All instance ids whose correctness the supplied semantic contract relies on."""
    found: set[str] = set()

    def walk(value: Any, key: str | None = None) -> None:
        if isinstance(value, dict):
            for child_key, child in value.items():
                # Open-world inventories are candidate discovery/audit hints, not
                # dependencies of every slot.  Actual visual dependencies are checked
                # separately from the completed pair's visual_grounding refs.
                if child_key in {
                    "mask_superset_inventory",
                    "mask_superset_inventory_by_time",
                    "object_inventory_prior",
                }:
                    continue
                walk(child, str(child_key))
        elif isinstance(value, list):
            for child in value:
                walk(child, key)
        elif isinstance(value, str) and key and (
            key.endswith("instance_id") or key.endswith("instance_ids")
        ):
            found.add(value)

    walk(candidate)
    return found


def _depends_on_action_target(candidate: dict[str, Any]) -> bool:
    if candidate.get("task_family") == "spatial_operation_instruction":
        return True
    if candidate.get("category") == "operation_state":
        return True
    return candidate.get("subtype") in {
        "self_motion", "localized_deformation", "centroid_displacement"
    }


def _normalise_object_ref(value: Any) -> str | None:
    text = str(value or "").strip()
    tag = re.fullmatch(r"tag\s*:\s*(\d+)", text, re.I)
    if tag and int(tag.group(1)) > 0:
        return f"tag:{int(tag.group(1))}"
    missing = re.fullmatch(r"unnumbered\s*:\s*([A-Z])", text, re.I)
    if missing:
        return f"unnumbered:{missing.group(1).upper()}"
    if text.lower() == "location":
        return "location"
    return None


def _normalise_ref_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    rows: list[str] = []
    for item in value:
        ref = _normalise_object_ref(item)
        if ref and ref not in rows:
            rows.append(ref)
    return rows


def _normalise_visual_grounding(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    ordinal = value.get("ordinal")
    if isinstance(ordinal, bool):
        ordinal = None
    else:
        try:
            ordinal = int(ordinal) if ordinal is not None else None
        except (TypeError, ValueError):
            ordinal = None
    return {
        "subcategory": _as_text(value.get("subcategory")) or None,
        "reference_side": _as_text(value.get("reference_side")) or None,
        "constraint_role": _as_text(value.get("constraint_role")) or None,
        "referent_ref": _normalise_object_ref(value.get("referent_ref")),
        "candidate_refs": _normalise_ref_list(value.get("candidate_refs")),
        "matching_refs": _normalise_ref_list(value.get("matching_refs")),
        "landmark_refs": _normalise_ref_list(value.get("landmark_refs")),
        "relation": _as_text(value.get("relation")).lower() or None,
        "transformed_relation": (
            _as_text(value.get("transformed_relation")).lower() or None
        ),
        "count_set_label": _as_text(value.get("count_set_label")) or None,
        "count_direction": _as_text(value.get("count_direction")).lower() or None,
        "ordinal": ordinal,
        "ordered_refs": _normalise_ref_list(value.get("ordered_refs")),
    }


def _visual_catalog(
    audit: dict[str, Any], visual_manifest: dict[str, Any] | None
) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    if isinstance(visual_manifest, dict):
        for row in visual_manifest.get("numbering") or []:
            if not isinstance(row, dict):
                continue
            try:
                tag = int(row.get("tag"))
            except (TypeError, ValueError):
                continue
            instance_id = str(row.get("instance_id") or "").strip()
            if tag <= 0 or not instance_id:
                continue
            catalog[f"tag:{tag}"] = {
                "kind": "numbered",
                "tag": tag,
                "instance_id": instance_id,
                "label": str(row.get("label") or instance_id),
                "retained_3d": bool(row.get("retained_3d")),
            }
    for row in audit.get("unnumbered_objects") or []:
        ref = str(row.get("ref") or "").upper()
        if re.fullmatch(r"[A-Z]", ref):
            catalog[f"unnumbered:{ref}"] = {
                "kind": "unnumbered",
                "ref": ref,
                "instance_id": None,
                "label": row.get("label"),
                "confidence": row.get("confidence"),
            }
    return catalog


def _declared_visual_contract_findings(
    candidate: dict[str, Any],
    model_pair: dict[str, Any],
    audit: dict[str, Any],
    visual_manifest: dict[str, Any] | None,
) -> list[dict[str, str]]:
    """Check model-declared disambiguation without independently judging pixels."""
    contract = candidate.get("semantic_contract") or {}
    if contract.get("generation_mode") != _VISUAL_GENERATION_MODE:
        return []
    grounding = _normalise_visual_grounding(model_pair.get("visual_grounding"))
    if not grounding:
        return []

    findings: list[dict[str, str]] = []
    if candidate.get("task_family") == "spatial_operation_instruction":
        original_actions = _action_lemmas(str(contract.get("original_instruction") or ""))
        question_actions = _action_lemmas(_as_text(model_pair.get("question_en")))
        missing_actions = sorted(original_actions - question_actions)
        if missing_actions:
            findings.append(
                _finding(
                    "original_action_chain_not_preserved",
                    ",".join(missing_actions),
                )
            )
    if (
        candidate.get("task_family") == "spatial_operation_instruction"
        and (
            model_pair.get("reference_mode") in {"descriptive", "locating", "region"}
            or grounding.get("constraint_role") == "descriptive_reference"
        )
    ):
        findings.append(_finding("relaxed_operation_reference_forbidden"))
    if grounding.get("constraint_role") != "referent_disambiguation":
        return findings

    candidate_refs = grounding.get("candidate_refs") or []
    referent_ref = grounding.get("referent_ref")
    if len(candidate_refs) < 2:
        findings.append(_finding("visual_candidate_count_below_two"))
    if grounding.get("matching_refs") != ([referent_ref] if referent_ref else []):
        findings.append(_finding("visual_constraint_not_unique"))
    if referent_ref not in candidate_refs:
        findings.append(_finding("visual_referent_not_in_candidate_set"))
    if model_pair.get("reference_mode") != "disambiguating":
        findings.append(_finding("reference_mode_mismatch", "disambiguating"))

    catalog = _visual_catalog(audit, visual_manifest)
    referent = catalog.get(str(referent_ref))
    if not referent:
        return findings
    referent_label = str(referent.get("label") or "").strip()
    referent_head = _label_head(referent_label)
    neutral_heads = {"object", "thing", "item", "part", "container"}
    candidate_heads = [
        _label_head(str((catalog.get(ref) or {}).get("label") or ""))
        for ref in candidate_refs
    ]
    question = _as_text(model_pair.get("question_en"))
    if (
        grounding.get("reference_side") == "operated_object"
        and grounding.get("landmark_refs")
    ):
        relation = str(grounding.get("relation") or "")
        original = str(contract.get("original_instruction") or "")
        for landmark_ref in grounding["landmark_refs"]:
            landmark_label = str(
                (catalog.get(str(landmark_ref)) or {}).get("label") or ""
            ).strip()
            if landmark_label and _original_binds_relation_to_label(
                original, relation, landmark_label
            ):
                findings.append(
                    _finding(
                        "original_destination_relation_reused_as_target_state",
                        f"{relation}:{landmark_label}",
                    )
                )
    named_candidate_count = sum(
        bool(label) and _label_present(label, question)
        for label in (
            str((catalog.get(ref) or {}).get("label") or "").strip()
            for ref in candidate_refs
        )
    )
    if (
        named_candidate_count < 2
        and referent_head
        and referent_head not in neutral_heads
        and candidate_heads.count(referent_head) == 1
        and re.search(rf"\b{re.escape(referent_head)}s?\b", question, re.I)
    ):
        findings.append(
            _finding("unique_referent_type_leaked_in_question", referent_head)
        )
    elif (
        named_candidate_count < 2
        and referent_label
        and _label_present(referent_label, question)
    ):
        same_label_count = sum(
            str((catalog.get(ref) or {}).get("label") or "").strip().lower()
            == referent_label.lower()
            for ref in candidate_refs
        )
        if same_label_count == 1:
            findings.append(
                _finding("unique_referent_label_leaked_in_question", referent_label)
            )
    return findings


def _manifest_frame_values(
    visual_manifest: dict[str, Any] | None, key: str, frame_idx: int
) -> Any:
    if not isinstance(visual_manifest, dict):
        return None
    rows = visual_manifest.get(key) or {}
    if not isinstance(rows, dict):
        return None
    return rows.get(frame_idx, rows.get(str(frame_idx)))


def _ordinal_present(ordinal: int, text: str) -> bool:
    words = {
        1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
        6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    }
    return bool(
        re.search(rf"\b{ordinal}(?:st|nd|rd|th)\b", text, re.I)
        or (ordinal in words and re.search(rf"\b{words[ordinal]}\b", text, re.I))
    )


def _scene_simple_question_is_axis_specific(relation: str, question: str) -> bool:
    """Require 2.2.1 visual questions to ask one unambiguous relation axis.

    A generic "where" question about a diagonal pair admits both, for example,
    ``right`` and ``front`` as true answers.  Naming the two alternatives makes
    GPT judge the requested axis from RGB instead of inheriting a graph-produced
    diagonal label.  Containment/support relations are already categorical.
    """
    lowered = question.lower()
    if relation in {"left", "right"}:
        return (
            ("left" in lowered and "right" in lowered)
            or "horizontal side" in lowered
        )
    if relation in {"front", "behind"}:
        return (
            "front" in lowered
            and ("behind" in lowered or "back" in lowered)
        ) or "depth direction" in lowered
    if relation in {"above", "below"}:
        return (
            "above" in lowered and ("below" in lowered or "under" in lowered)
        ) or "vertical relation" in lowered
    if relation in {"front-left", "front-right", "behind-left", "behind-right"}:
        return _direction_present(relation, question) or "diagonal" in lowered
    return relation in {"inside", "on"}


def _validate_visual_cardinal_relation(
    findings: list[dict[str, str]],
    relation: str,
    referent: str | None,
    landmark: str | None,
    candidate: dict[str, Any],
    audit: dict[str, Any],
    visual_manifest: dict[str, Any] | None,
    *,
    require_dominant_axis: bool,
) -> None:
    """Record an advisory mask-centroid comparison for a GPT visual direction.

    SAM may clip, merge, or drift even when GPT can judge the whole object correctly
    in clean RGB.  Consequently this diagnostic can never reject a pair.  It uses the
    dataset's fixed image convention only to expose disagreements for later audits:
    screen-right is robot-right, and a higher image location is farther/``front``.
    If either mask was reported faulty, the centroid comparison is skipped entirely.
    """
    if relation not in {"left", "right", "front", "behind"}:
        return
    refs = [referent, landmark]
    if any(not isinstance(ref, str) or not ref.startswith("tag:") for ref in refs):
        return
    tags = {int(str(ref).split(":", 1)[1]) for ref in refs}
    faulted_tags = {
        int(number)
        for fault in audit.get("faults") or []
        for number in fault.get("numbers") or []
        if isinstance(number, int)
    }
    if tags & faulted_tags:
        return

    frames = (candidate.get("frame_refs") or {}).get("frames") or []
    frame_idx = int(frames[0]) if frames else 0
    measured = _manifest_frame_values(
        visual_manifest, "mask_measurements_by_frame", frame_idx
    )
    if not isinstance(measured, list):
        return
    positions: dict[str, tuple[float, float]] = {}
    for row in measured:
        if not isinstance(row, dict):
            continue
        centre = row.get("centroid_px")
        if not isinstance(centre, list) or len(centre) != 2:
            continue
        try:
            positions[f"tag:{int(row['tag'])}"] = (
                float(centre[0]), float(centre[1])
            )
        except (KeyError, TypeError, ValueError):
            continue
    if referent not in positions or landmark not in positions:
        return

    dx = positions[referent][0] - positions[landmark][0]
    dy = positions[referent][1] - positions[landmark][1]
    if relation in {"left", "right"}:
        axis_delta, cross_delta = dx, dy
        expected = "right" if dx > 0 else "left"
    else:
        axis_delta, cross_delta = dy, dx
        expected = "front" if dy < 0 else "behind"
    if abs(axis_delta) < 8.0:
        findings.append(_finding("visual_relation_axis_near_tie", relation, WARN))
        return
    if require_dominant_axis and abs(axis_delta) - abs(cross_delta) < 8.0:
        findings.append(_finding("visual_relation_not_dominant", relation, WARN))
        return
    if relation != expected:
        findings.append(
            _finding(
                "visual_relation_axis_mismatch",
                f"advisory SAM-centroid audit expects {expected}; clean RGB/GPT remains authoritative",
                WARN,
            )
        )


def _camera_turn_present(turn: str, question: str) -> bool:
    lowered = question.lower()
    return turn in {"left", "right"} and turn in lowered and bool(
        re.search(r"\b90\s*(?:degrees?|°)?", lowered)
    )


def _validate_numbered_visual_order(
    findings: list[dict[str, str]],
    grounding: dict[str, Any],
    candidate: dict[str, Any],
    visual_manifest: dict[str, Any] | None,
) -> None:
    """Record an advisory SAM-centroid ordering check without making pixels metric.

    A mask can omit part of an object and move its centroid, so this check must not
    overrule the ordering GPT reads from the whole objects in clean RGB.  It remains
    useful as a warning for offline audits.  Pixel values are never converted to metres
    or centimetres, and depth ordering is deliberately left to clean RGB.
    """
    direction = grounding.get("count_direction")
    if direction not in {
        "from left to right", "from right to left",
        "from top to bottom", "from bottom to top",
    }:
        return
    ordered = grounding.get("ordered_refs") or []
    if not ordered or any(not ref.startswith("tag:") for ref in ordered):
        return
    frames = (candidate.get("frame_refs") or {}).get("frames") or []
    frame_idx = int(frames[0]) if frames else 0
    measured = _manifest_frame_values(
        visual_manifest, "mask_measurements_by_frame", frame_idx
    )
    if not isinstance(measured, list):
        return
    position: dict[str, tuple[float, float]] = {}
    for row in measured:
        if not isinstance(row, dict):
            continue
        centre = row.get("centroid_px")
        if not isinstance(centre, list) or len(centre) != 2:
            continue
        try:
            position[f"tag:{int(row['tag'])}"] = (float(centre[0]), float(centre[1]))
        except (KeyError, TypeError, ValueError):
            continue
    if any(ref not in position for ref in ordered):
        return
    axis = 0 if "left" in direction or "right" in direction else 1
    reverse = direction in {"from right to left", "from bottom to top"}
    expected = sorted(ordered, key=lambda ref: position[ref][axis], reverse=reverse)
    gaps = [
        abs(position[expected[index]][axis] - position[expected[index - 1]][axis])
        for index in range(1, len(expected))
    ]
    if any(gap < 8.0 for gap in gaps):
        findings.append(_finding("visual_count_order_near_tie", severity=WARN))
    elif expected != ordered:
        findings.append(
            _finding(
                "visual_count_order_mismatch",
                f"advisory SAM-centroid order is {expected} for {direction}; clean RGB/GPT remains authoritative",
                WARN,
            )
        )


def _validate_visual_grounding(
    output: dict[str, Any],
    model_pair: dict[str, Any],
    candidate: dict[str, Any],
    audit: dict[str, Any],
    blocking_fault_ids: set[str],
    visual_manifest: dict[str, Any] | None,
) -> bool:
    """Validate the semantics GPT selected for one open-world non-metric slot.

    Returns true for ``model_visual_relative`` candidates so the caller can use the
    realized reference metadata instead of the deterministic strike-out contract.
    This includes the final-frame destination camera slot as well as 2.1.1/2.2.1.
    """
    contract = candidate.get("semantic_contract") or {}
    dynamic = contract.get("generation_mode") == _VISUAL_GENERATION_MODE
    raw = model_pair.get("visual_grounding")
    if not dynamic:
        if raw not in (None, {}):
            output["findings"].append(
                _finding("visual_grounding_on_deterministic_slot")
            )
        output["visual_grounding"] = None
        return False

    findings = output["findings"]
    grounding = _normalise_visual_grounding(raw)
    if grounding is None:
        findings.append(_finding("visual_grounding_missing"))
        return True
    output["visual_grounding"] = grounding

    requested = contract.get("requested_subcategory")
    if requested not in _VISUAL_SUBCATEGORIES:
        findings.append(_finding("invalid_requested_visual_subcategory", str(requested)))
    if grounding["subcategory"] != requested:
        findings.append(
            _finding("visual_subcategory_mismatch", f"expected {requested}")
        )

    family = candidate.get("task_family")
    destination_camera = (
        candidate.get("subtype")
        == "visual_destination_camera_rotation_request"
    )
    side = grounding.get("reference_side")
    role = grounding.get("constraint_role")
    referent = grounding.get("referent_ref")
    allowed_sides = contract.get("allowed_reference_sides")
    if allowed_sides and side not in allowed_sides:
        findings.append(_finding("visual_reference_side_not_allowed", str(side)))

    if family == "spatial_relation_qa":
        if side != "scene_subject" or role != "scene_question":
            findings.append(_finding("invalid_scene_visual_grounding_role"))
    elif side == "destination_location":
        valid_goal_subcategory = requested == "1.a_relation_simple" or (
            destination_camera and requested == "camera_rotation"
        )
        if not valid_goal_subcategory or role != "goal_specification":
            findings.append(_finding("invalid_visual_goal_specification"))
        if referent != "location":
            findings.append(_finding("visual_goal_referent_must_be_location"))
        if grounding["candidate_refs"] or grounding["matching_refs"]:
            findings.append(_finding("visual_goal_has_discrete_candidate_set"))
    else:
        if side not in {"operated_object", "destination"}:
            findings.append(_finding("invalid_operation_visual_reference_side", str(side)))
        if role != "referent_disambiguation":
            findings.append(_finding("visual_operation_not_disambiguating"))
        if len(grounding["candidate_refs"]) < 2:
            findings.append(_finding("visual_candidate_count_below_two"))
        if grounding["matching_refs"] != ([referent] if referent else []):
            findings.append(_finding("visual_constraint_not_unique"))
        if referent not in grounding["candidate_refs"]:
            findings.append(_finding("visual_referent_not_in_candidate_set"))
        if model_pair.get("reference_mode") != "disambiguating":
            findings.append(_finding("reference_mode_mismatch", "disambiguating"))
        note = _as_text(model_pair.get("disambiguation"))
        if not note:
            findings.append(_finding("disambiguation_missing"))
        elif len(note.split()) > 20:
            findings.append(_finding("disambiguation_too_long"))

    if role != "referent_disambiguation" and (
        model_pair.get("reference_mode") not in (None, "")
        or model_pair.get("disambiguation") not in (None, "")
    ):
        findings.append(_finding("reference_metadata_on_nonrelative_slot"))

    all_refs = [
        *grounding["candidate_refs"], *grounding["matching_refs"],
        *grounding["landmark_refs"], *grounding["ordered_refs"],
    ]
    if referent:
        all_refs.append(referent)
    catalog = _visual_catalog(audit, visual_manifest)
    action_audit = audit.get("action_target_audit") or {}
    audited_target_ref = str(action_audit.get("operated_target_ref") or "")
    target_audit_controls_slot = (
        family == "spatial_operation_instruction"
        and contract.get("visual_target_correction_allowed") is True
    )
    if target_audit_controls_slot:
        if action_audit.get("status") in {"consistent", "corrected"}:
            if audited_target_ref not in catalog:
                findings.append(
                    _finding("audited_operated_target_ref_unresolvable", audited_target_ref)
                )
            else:
                audited_ids = [
                    str(
                        catalog[audited_target_ref].get("instance_id")
                        or audited_target_ref
                    )
                ]
                output["resolved_instance_ids"] = audited_ids
                output["resolved_labels"] = [
                    str(catalog[audited_target_ref].get("label") or audited_ids[0])
                ]
                if not _same_string_list(
                    model_pair.get("resolved_instance_ids"), audited_ids
                ):
                    findings.append(_finding("audited_operated_target_id_mismatch"))
        else:
            findings.append(_finding("visual_operated_target_not_established"))
    object_refs = [ref for ref in all_refs if ref != "location"]
    unknown = sorted({ref for ref in object_refs if ref not in catalog})
    for ref in unknown:
        findings.append(_finding("unknown_visual_object_ref", ref))
    unsure = sorted({
        ref for ref in object_refs
        if ref in catalog and catalog[ref].get("confidence") == "unsure"
    })
    for ref in unsure:
        findings.append(_finding("unsure_visual_object_ref", ref))

    frames = (candidate.get("frame_refs") or {}).get("frames") or []
    frame_idx = int(frames[0]) if frames else 0
    visible = _manifest_frame_values(
        visual_manifest, "visible_tags_by_frame", frame_idx
    )
    visible_tags = {
        int(item) for item in (visible or [])
        if isinstance(item, (int, float, str)) and str(item).isdigit()
    }
    for ref in sorted(set(object_refs)):
        if ref.startswith("tag:") and visible is not None:
            if int(ref.split(":", 1)[1]) not in visible_tags:
                findings.append(_finding("visual_ref_not_visible_at_frame", ref))

    referenced_ids = {
        str(catalog[ref]["instance_id"])
        for ref in object_refs
        if ref in catalog and catalog[ref].get("instance_id")
    }
    bad_ids = sorted(referenced_ids & blocking_fault_ids)
    if bad_ids:
        findings.append(
            _finding("visual_grounding_depends_on_blocking_mask_fault", ",".join(bad_ids))
        )
    grounded_unnumbered = sorted({
        ref.split(":", 1)[1]
        for ref in object_refs if ref.startswith("unnumbered:")
    })
    reported_unnumbered = sorted(output.get("uses_unnumbered") or [])
    missing_reported = sorted(
        set(grounded_unnumbered) - set(reported_unnumbered)
    )
    if missing_reported:
        # ``uses_unnumbered`` duplicates information already expressed more
        # precisely by visual_grounding refs.  Derive an omitted copy instead of
        # rejecting a semantically correct QA; keep a warning for auditability.
        reported_unnumbered = sorted(
            set(reported_unnumbered) | set(missing_reported)
        )
        output["uses_unnumbered"] = reported_unnumbered
        findings.append(
            _finding(
                "uses_unnumbered_derived_from_visual_grounding",
                ",".join(missing_reported),
                WARN,
            )
        )
    # Extra reported refs are allowed when the preserved original instruction relies
    # on an unnumbered destination outside this slot's newly selected spatial phrase.
    # The label must appear in the actual QA text, so the field cannot become a bag of
    # unrelated audit objects.
    natural = f"{_as_text(model_pair.get('question_en'))} {_as_text(model_pair.get('answer_en'))}"
    by_ref = {str(row.get("ref")): row for row in audit.get("unnumbered_objects") or []}
    for ref in set(reported_unnumbered) - set(grounded_unnumbered):
        label = str((by_ref.get(ref) or {}).get("label") or "")
        if not label or not _label_present(label, natural):
            findings.append(_finding("unrelated_unnumbered_ref_reported", ref))

    def realized_ids(refs: list[str]) -> list[str]:
        return [
            str(catalog[ref].get("instance_id") or ref)
            for ref in refs
            if ref in catalog
        ]

    # Dynamic slots have no planner-selected scene subject/landmark by design. Derive
    # final metadata from validated refs instead of trusting the model's free-form ID
    # arrays. For operation slots the fixed resolved ID remains the operated object.
    if family == "spatial_relation_qa":
        output["resolved_instance_ids"] = realized_ids([referent] if referent else [])
        output["resolved_labels"] = [
            str(catalog[referent].get("label"))
        ] if referent in catalog else []
    output["landmark_instance_ids"] = realized_ids(grounding["landmark_refs"])
    output["landmark_labels"] = [
        str(catalog[ref].get("label"))
        for ref in grounding["landmark_refs"] if ref in catalog
    ]

    if side == "operated_object" and referent in catalog:
        if target_audit_controls_slot:
            if referent != audited_target_ref:
                findings.append(_finding("visual_operated_object_mismatch"))
        else:
            expected_ids = candidate.get("resolved_instance_ids") or []
            actual_id = catalog[referent].get("instance_id")
            if not expected_ids or actual_id != expected_ids[0]:
                findings.append(_finding("visual_operated_object_mismatch"))

    relation = grounding.get("relation")
    question = _as_text(model_pair.get("question_en"))
    answer = _as_text(model_pair.get("answer_en"))
    language = f"{question} {answer}"
    if requested == "camera_rotation":
        if destination_camera:
            if (
                family != "spatial_operation_instruction"
                or candidate.get("category") != "complex_spatial_reasoning"
                or side != "destination_location"
            ):
                findings.append(_finding("visual_destination_camera_in_wrong_slot"))
        elif candidate.get("subtype") != "camera_rotation" or family != "spatial_relation_qa":
            findings.append(_finding("visual_camera_rotation_in_wrong_slot"))
        planar_relations = {
            "left", "right", "front", "behind",
            "front-left", "front-right", "behind-left", "behind-right",
        }
        if relation not in planar_relations:
            findings.append(_finding("invalid_camera_baseline_relation", str(relation)))
        if len(grounding["landmark_refs"]) != 1:
            findings.append(_finding("visual_camera_landmark_count_mismatch"))
        if not destination_camera:
            expected_source_ids = [
                str(value) for value in candidate.get("resolved_instance_ids") or []
            ]
            expected_landmark_ids = [
                str(value) for value in candidate.get("landmark_instance_ids") or []
            ]
            if output.get("resolved_instance_ids") != expected_source_ids:
                findings.append(_finding("visual_camera_source_mismatch"))
            if output.get("landmark_instance_ids") != expected_landmark_ids:
                findings.append(_finding("visual_camera_landmark_mismatch"))

        turn = str(contract.get("camera_turn") or "")
        transformed = (
            _camera_relation_after_turn(str(relation), turn)
            if relation in planar_relations
            else None
        )
        reported_transformed = grounding.get("transformed_relation")
        if transformed is None:
            findings.append(_finding("invalid_camera_rotation_mapping"))
        elif reported_transformed != transformed:
            findings.append(
                _finding(
                    "camera_transformed_relation_mismatch",
                    f"expected {transformed}",
                )
            )
        else:
            grounding["transformed_relation"] = transformed
        if not _camera_turn_present(turn, question):
            findings.append(_finding("camera_turn_missing_from_question", turn))
        transformed_language = question if destination_camera else answer
        if transformed and not _direction_present(transformed, transformed_language):
            findings.append(_finding(
                "camera_rotation_result_mismatch" if destination_camera
                else "camera_rotation_answer_mismatch",
                transformed,
            ))
        elif transformed and not destination_camera:
            transformed_components = set(transformed.split("-"))
            for other in {"left", "right", "front", "behind"} - transformed_components:
                if _direction_present(other, answer):
                    findings.append(
                        _finding("camera_rotation_answer_not_cardinal", other)
                    )
                    break
        rationale = _as_text(model_pair.get("rationale_en"))
        if relation and not _direction_present(str(relation), rationale):
            findings.append(_finding("camera_baseline_missing_from_rationale", str(relation)))
        elif relation == turn and rationale.lower().count(str(relation)) < 2:
            findings.append(_finding("camera_baseline_not_separate_from_turn", str(relation)))
        if transformed and not _direction_present(transformed, rationale):
            findings.append(_finding("camera_result_missing_from_rationale", transformed))
        # The continuous endpoint has no numbered referent mask.  Its RGB relation
        # cannot be audited by the legacy SAM-centroid diagnostic, so strict mode
        # checks only the model's structured turn mapping for this optional slot.
        if not destination_camera:
            _validate_visual_cardinal_relation(
                findings,
                str(relation),
                referent,
                grounding["landmark_refs"][0] if len(grounding["landmark_refs"]) == 1 else None,
                candidate,
                audit,
                visual_manifest,
                require_dominant_axis=True,
            )
    elif requested == "1.a_relation_simple":
        if relation not in _SIMPLE_VISUAL_RELATIONS:
            findings.append(_finding("invalid_visual_simple_relation", str(relation)))
        if not grounding["landmark_refs"]:
            findings.append(_finding("visual_landmark_missing"))
        if relation in _SIMPLE_VISUAL_RELATIONS and not _direction_present(
            str(relation), language
        ):
            findings.append(_finding("visual_relation_missing_from_text", str(relation)))
        if (
            family == "spatial_relation_qa"
            and relation in _SIMPLE_VISUAL_RELATIONS
            and not _scene_simple_question_is_axis_specific(str(relation), question)
        ):
            findings.append(_finding("visual_scene_question_not_axis_specific"))
        if family == "spatial_relation_qa" and relation in _SIMPLE_VISUAL_RELATIONS:
            _validate_visual_cardinal_relation(
                findings,
                str(relation),
                referent,
                grounding["landmark_refs"][0] if len(grounding["landmark_refs"]) == 1 else None,
                candidate,
                audit,
                visual_manifest,
                require_dominant_axis=False,
            )
    elif requested == "1.b_comparison":
        if relation not in _COMPARISON_VISUAL_RELATIONS:
            findings.append(_finding("invalid_visual_comparison_relation", str(relation)))
        if not grounding["landmark_refs"]:
            findings.append(_finding("visual_landmark_missing"))
        comparison_words = {
            "nearest": ("nearest", "closest"),
            "farthest": ("farthest", "furthest"),
            "nearer": ("nearer", "closer"),
            "farther": ("farther", "further"),
        }.get(relation, ())
        if comparison_words and not any(word in language.lower() for word in comparison_words):
            findings.append(_finding("visual_comparison_missing_from_text", str(relation)))
    elif requested == "1.c_counting":
        if relation != "counting":
            findings.append(_finding("visual_count_relation_must_be_counting"))
        direction = grounding.get("count_direction")
        ordered = grounding["ordered_refs"]
        ordinal = grounding.get("ordinal")
        if direction not in _COUNT_DIRECTIONS:
            findings.append(_finding("invalid_visual_count_direction", str(direction)))
        elif direction not in question.lower():
            findings.append(_finding("visual_count_direction_missing_from_question", direction))
        if not grounding.get("count_set_label"):
            findings.append(_finding("visual_count_set_label_missing"))
        elif grounding["count_set_label"].lower() not in question.lower():
            findings.append(_finding("visual_count_set_missing_from_question"))
        if len(ordered) < 2 or len(set(ordered)) != len(ordered):
            findings.append(_finding("invalid_visual_count_ordered_set"))
        if set(grounding["candidate_refs"]) != set(ordered):
            findings.append(_finding("visual_count_candidates_not_complete_ordered_set"))
        if not isinstance(ordinal, int) or ordinal < 1 or ordinal > len(ordered):
            findings.append(_finding("invalid_visual_count_ordinal", str(ordinal)))
        elif referent != ordered[ordinal - 1]:
            findings.append(_finding("visual_count_ordinal_referent_mismatch"))
        elif not _ordinal_present(ordinal, question):
            findings.append(_finding("visual_count_ordinal_missing_from_question"))
        _validate_numbered_visual_order(
            findings, grounding, candidate, visual_manifest
        )

    if requested != "camera_rotation" and grounding.get("transformed_relation") is not None:
        findings.append(_finding("transformed_relation_on_non_camera_slot"))

    if _metric_values(language, chinese=False):
        findings.append(_finding("metric_forbidden_in_visual_relative_slot"))

    if grounding:
        realized = json.dumps(
            {"slot_id": candidate.get("slot_id"), "visual_grounding": grounding},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        output["realized_semantic_checksum"] = hashlib.sha256(
            realized.encode("utf-8")
        ).hexdigest()[:16]
    return True


def _validate_visual_contract(
    output: dict[str, Any],
    model_pair: dict[str, Any],
    candidate: dict[str, Any],
    audit: dict[str, Any],
    blocking_fault_ids: set[str],
) -> None:
    findings = output["findings"]
    findings.extend(
        finding
        for finding in audit["audit_findings"]
        if finding["severity"] == ERROR
    )
    forbidden_fields = sorted(
        key for key in model_pair if str(key).endswith("_zh")
    )
    if forbidden_fields:
        findings.append(_finding("localized_output_fields_forbidden", ",".join(forbidden_fields)))

    raw_uses = model_pair.get("uses_unnumbered")
    if not isinstance(raw_uses, list):
        findings.append(_finding("uses_unnumbered_must_be_array"))
    sure_refs = {
        row["ref"]
        for row in audit["unnumbered_objects"]
        if row.get("confidence") == "sure"
    }
    for ref in output["uses_unnumbered"]:
        if ref not in sure_refs:
            findings.append(_finding("unknown_or_unsure_unnumbered_ref", ref))

    bad_dependencies = sorted(
        _candidate_dependency_ids(candidate) & blocking_fault_ids
    )
    if bad_dependencies:
        findings.append(
            _finding("completed_pair_depends_on_blocking_mask_fault", ",".join(bad_dependencies))
        )

    action_status = (audit.get("action_target_audit") or {}).get("status")
    if action_status in {"mismatch", "uncertain"} and _depends_on_action_target(candidate):
        findings.append(_finding("completed_pair_depends_on_unverified_action_target", str(action_status)))


def _validate_refusal(
    output: dict[str, Any], model_pair: dict[str, Any], candidate: dict[str, Any]
) -> None:
    findings = output["findings"]
    if model_pair.get("semantic_checksum") != candidate["semantic_checksum"]:
        findings.append(_finding("semantic_checksum_mismatch"))
    dynamic = (candidate.get("semantic_contract") or {}).get(
        "generation_mode"
    ) == _VISUAL_GENERATION_MODE
    if not dynamic:
        if not _same_string_list(model_pair.get("resolved_instance_ids"), candidate["resolved_instance_ids"]):
            findings.append(_finding("resolved_instance_ids_mismatch"))
        if not _same_string_list(model_pair.get("landmark_instance_ids"), candidate["landmark_instance_ids"]):
            findings.append(_finding("landmark_instance_ids_mismatch"))
    for field in ("question_en", "answer_en", "rationale_en"):
        if model_pair.get(field) not in (None, ""):
            findings.append(_finding("refusal_contains_text", field))
    if _as_list(model_pair.get("options_en")):
        findings.append(_finding("refusal_contains_options"))
    if model_pair.get("correct_option") not in (None, ""):
        findings.append(_finding("refusal_contains_correct_option"))
    if _string_list(model_pair.get("uses_unnumbered")):
        findings.append(_finding("refusal_uses_unnumbered"))
    if model_pair.get("visual_grounding") not in (None, {}):
        findings.append(_finding("refusal_contains_visual_grounding"))


def _validate_operation_contract(
    output: dict[str, Any], candidate: dict[str, Any]
) -> None:
    if candidate.get("task_family") != "spatial_operation_instruction":
        return
    findings = output["findings"]
    contract = candidate.get("semantic_contract") or {}
    if contract.get("generation_mode") == _VISUAL_GENERATION_MODE:
        visual_category_ok = candidate.get("category") == "spatial_relative_reference" or (
            candidate.get("category") == "complex_spatial_reasoning"
            and candidate.get("subtype")
            == "visual_destination_camera_rotation_request"
        )
        if not visual_category_ok:
            findings.append(_finding("visual_generation_in_wrong_operation_category"))
        if contract.get("constraint_role") != "visual_generation":
            findings.append(_finding("invalid_visual_generation_contract"))
        return
    role = contract.get("constraint_role")
    if role not in {
        "referent_disambiguation", "motion_specification", "goal_specification"
    }:
        findings.append(_finding("invalid_operation_constraint_role", str(role)))
        return
    if candidate.get("category") == "spatial_relative_reference" and role != "referent_disambiguation":
        findings.append(_finding("non_disambiguating_operation_relative_contract"))
    if role != "referent_disambiguation":
        return
    if contract.get("expected_reference_mode") != "disambiguating":
        findings.append(_finding("non_disambiguating_operation_reference_contract"))
    strikeout = (candidate.get("evidence") or {}).get("strikeout_test") or {}
    candidates = strikeout.get("candidate_instance_ids_without_spatial_constraint")
    matches = strikeout.get("matching_instance_ids_with_spatial_constraint")
    if not isinstance(candidates, list) or len(candidates) < 2:
        findings.append(_finding("strikeout_candidate_count_below_two"))
    if not isinstance(matches, list) or matches != candidate.get("resolved_instance_ids"):
        findings.append(_finding("spatial_constraint_not_unique"))
    if strikeout.get("spatial_constraint_required_for_unique_reference") is not True:
        findings.append(_finding("spatial_constraint_not_required"))


def _validate_completed(
    output: dict[str, Any], model_pair: dict[str, Any], candidate: dict[str, Any]
) -> None:
    findings = output["findings"]
    if model_pair.get("semantic_checksum") != candidate["semantic_checksum"]:
        findings.append(_finding("semantic_checksum_mismatch"))
    dynamic = (candidate.get("semantic_contract") or {}).get(
        "generation_mode"
    ) == _VISUAL_GENERATION_MODE
    if not dynamic:
        if not _same_string_list(model_pair.get("resolved_instance_ids"), candidate["resolved_instance_ids"]):
            findings.append(_finding("resolved_instance_ids_mismatch"))
        if not _same_string_list(model_pair.get("landmark_instance_ids"), candidate["landmark_instance_ids"]):
            findings.append(_finding("landmark_instance_ids_mismatch"))
    _validate_operation_contract(output, candidate)

    fields = {
        name: _as_text(model_pair.get(name))
        for name in ("question_en", "answer_en")
    }
    for name, text in fields.items():
        if not text:
            findings.append(_finding("empty_english_field", name))
        elif _NA.search(text):
            findings.append(_finding("n_a_forbidden", name))
    for name in ("question_en", "answer_en"):
        if fields[name] and not _LATIN.search(fields[name]):
            findings.append(_finding("english_field_not_english", name))

    natural_values = [
        *fields.values(),
        _as_text(model_pair.get("rationale_en")),
        _as_text(model_pair.get("disambiguation")),
    ]
    natural_values.extend(str(item) for item in _as_list(model_pair.get("options_en")))
    natural = "\n".join(natural_values)
    if _CJK.search(natural):
        findings.append(_finding("chinese_text_forbidden"))
    supplied_ids = [*candidate["resolved_instance_ids"], *candidate["landmark_instance_ids"]]
    if _RAW_ID.search(natural) or any(instance_id and instance_id in natural for instance_id in supplied_ids):
        findings.append(_finding("raw_instance_id_in_language"))
    if _RAW_TAG.search(natural):
        findings.append(_finding("raw_mask_tag_in_language"))

    if candidate["task_family"] == "spatial_relation_qa":
        expected_en = _frame_prefix(candidate)
        if not fields["question_en"].startswith(expected_en):
            findings.append(_finding("bad_english_frame_prefix", expected_en))

    contract = candidate.get("semantic_contract") or {}
    if contract.get("generation_mode") != _VISUAL_GENERATION_MODE:
        expected_mode = contract.get("expected_reference_mode")
        if expected_mode:
            if model_pair.get("reference_mode") != expected_mode:
                findings.append(_finding("reference_mode_mismatch", str(expected_mode)))
            disambiguation = _as_text(model_pair.get("disambiguation"))
            if not disambiguation:
                findings.append(_finding("disambiguation_missing"))
            elif len(disambiguation.split()) > 20:
                findings.append(_finding("disambiguation_too_long"))
        elif model_pair.get("reference_mode") not in (None, "") or model_pair.get("disambiguation") not in (None, ""):
            findings.append(_finding("reference_metadata_on_nonrelative_slot"))

    complex_pair = candidate["category"] == "complex_spatial_reasoning"
    rationale_en = _as_text(model_pair.get("rationale_en"))
    if complex_pair:
        if not rationale_en:
            findings.append(_finding("complex_rationale_missing"))
        if _sentence_count(rationale_en) > 2:
            findings.append(_finding("complex_rationale_too_long"))
    elif rationale_en:
        findings.append(_finding("noncomplex_rationale_forbidden"))

    options_en = _as_list(model_pair.get("options_en"))
    if candidate["question_format"] == "multiple_choice":
        if len(options_en) != 4 or _option_letters(options_en) != list("ABCD"):
            findings.append(_finding("bad_english_options"))
        if model_pair.get("correct_option") != candidate.get("correct_option"):
            findings.append(_finding("correct_option_mismatch"))
        expected_letter = str(candidate.get("correct_option") or "")
        if fields["answer_en"] != expected_letter:
            findings.append(_finding("mcq_answer_en_not_letter_only", expected_letter))
        option_contract = candidate.get("options_contract") or []
        for index, expected in enumerate(option_contract):
            if index >= len(options_en):
                break
            semantic = str(expected.get("semantic") or "")
            if semantic.endswith("cm"):
                value = float(semantic[:-2])
                if not _metric_present(value, str(options_en[index]), chinese=False):
                    findings.append(_finding("english_option_semantic_mismatch", expected.get("letter", "")))
            elif semantic and not _direction_present(semantic, str(options_en[index])):
                findings.append(_finding("direction_option_semantic_mismatch", expected.get("letter", "")))
    else:
        if options_en or model_pair.get("correct_option") not in (None, ""):
            findings.append(_finding("direct_answer_has_options"))

    metric = candidate.get("metric")
    if metric:
        expected_cm = float(metric["value_cm"])
        metric_en = " ".join([
            fields["question_en"], fields["answer_en"], *map(str, options_en)
        ])
        if not _metric_present(expected_cm, metric_en, chinese=False):
            findings.append(_finding("expected_metric_missing_en", f"about {expected_cm:g} cm"))
        if "about" not in metric_en.lower() and "approximately" not in metric_en.lower():
            findings.append(_finding("metric_not_approximate_en"))

    direction = (
        contract.get("answer_direction_code")
        or contract.get("direction_code")
        or contract.get("relation_code")
        or contract.get("target_side")
    )
    if direction and candidate["question_format"] != "multiple_choice":
        # Operation references express the constraint in the question; scene QA puts
        # the resolved direction in the answer.  Keeping them separate prevents a
        # camera-turn phrase in the question from accidentally validating a wrong
        # scene answer.
        if candidate["task_family"] == "spatial_relation_qa":
            direction_en = fields["answer_en"]
        elif contract.get("constraint_role") == "motion_specification":
            direction_en = fields["answer_en"]
        else:
            direction_en = fields["question_en"]
        if not _direction_present(str(direction), direction_en):
            findings.append(_finding("expected_direction_missing", str(direction)))
        elif (
            candidate.get("subtype") in {"camera_rotation", "pairwise_camera_rotation"}
            and contract.get("target_side") == contract.get("camera_turn")
            ):
            # One occurrence names the camera turn and a second must name the target
            # side. This catches the otherwise ambiguous "turn right ... object left"
            # failure when the contract expects right.
            term = str(direction).split("-")[-1]
            en_terms, _ = _DIRECTION_TERMS.get(term, ((), ()))
            en_hits = max((direction_en.lower().count(value) for value in en_terms), default=0)
            if en_hits < 2:
                findings.append(_finding("camera_target_side_not_separate_from_turn", str(direction)))

    count_direction = contract.get("count_direction")
    if count_direction in {"from nearest to farthest", "from farthest to nearest"}:
        if str(count_direction).lower() not in fields["question_en"].lower():
            findings.append(_finding("depth_count_wording_mismatch_en", str(count_direction)))
        if re.search(r"\bfrom\s+the\s+(?:front|back)\b", fields["question_en"], re.I):
            findings.append(_finding("front_back_depth_count_forbidden_en"))

    answer_label = contract.get("answer_label")
    if (answer_label and candidate["question_format"] != "multiple_choice"
            and not _label_present(str(answer_label), fields["answer_en"])):
        findings.append(_finding("expected_answer_label_missing_en", str(answer_label)))
    if (candidate["task_family"] == "spatial_operation_instruction"
            and candidate["question_format"] != "multiple_choice"):
        for label in candidate.get("resolved_labels") or []:
            if not _label_present(str(label), fields["answer_en"]):
                findings.append(_finding("operated_label_missing_from_answer_en", str(label)))


_DELIVERY_TARGETS: dict[str, dict[str, int]] = {
    "spatial_operation_instruction": {
        "spatial_relative_reference": 2,
        "spatial_distance_reference": 3,
        "complex_spatial_reasoning": 1,
    },
    "spatial_relation_qa": {
        "spatial_relative_relation": 3,
        "spatial_distance": 2,
        "complex_spatial_reasoning": 1,
    },
}
_DELIVERY_MAXIMA: dict[str, dict[str, int]] = {
    "spatial_operation_instruction": {
        "spatial_relative_reference": 6,
        "spatial_distance_reference": 3,
        "complex_spatial_reasoning": 2,
    },
    "spatial_relation_qa": {
        "spatial_relative_relation": 6,
        "spatial_distance": 2,
        "complex_spatial_reasoning": 2,
    },
}


def _delivery_subcategory(pair: dict[str, Any]) -> str:
    taxonomy = pair.get("taxonomy") or {}
    return str(taxonomy.get("subcategory") or pair.get("subtype") or "unknown")


def _diverse_prefix(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for row in rows:
        subtype = _delivery_subcategory(row)
        if subtype in used:
            continue
        selected.append(row)
        used.add(subtype)
        if len(selected) >= limit:
            return selected
    for row in rows:
        if row not in selected:
            selected.append(row)
            if len(selected) >= limit:
                break
    return selected


def _weighted_operation_relative_prefix(
    rows: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """Keep a final-placement relation and up to two distinct counts."""
    landing = [
        row
        for row in rows
        if (
            (row.get("visual_grounding") or {}).get("reference_side")
            == "destination_location"
            or row.get("subtype") == "visual_prospective_goal_location_request"
        )
    ]
    counting = [
        row for row in rows if _delivery_subcategory(row) == "counting"
    ]
    selected = landing[:1] if limit > 0 else []
    selected.extend(counting[: min(2, max(0, limit - len(selected)))])
    selected_ids = {row["slot_id"] for row in selected}
    remainder = [row for row in rows if row["slot_id"] not in selected_ids]
    selected.extend(_diverse_prefix(remainder, limit - len(selected)))
    return selected[:limit]


def _weighted_operation_distance_prefix(
    rows: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """Keep one verified destination metric when the evidence supplied it."""
    destination = [
        row
        for row in rows
        if (row.get("semantic_contract") or {}).get("reference_side")
        == "destination"
        or (row.get("semantic_contract") or {}).get("constraint_role")
        == "goal_specification"
    ]
    selected = destination[:1] if limit > 0 else []
    selected_ids = {row["slot_id"] for row in selected}
    remainder = [row for row in rows if row["slot_id"] not in selected_ids]
    selected.extend(_diverse_prefix(remainder, limit - len(selected)))
    return selected[:limit]


def _select_delivery(
    validated: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Prefer metric rows when present and backfill with visual rows when absent."""
    delivered: list[dict[str, Any]] = []
    for family, targets in _DELIVERY_TARGETS.items():
        family_rows = [row for row in validated if row.get("task_family") == family]
        effective_targets = dict(targets)
        selected: list[dict[str, Any]] = []
        for category, target in effective_targets.items():
            category_rows = [
                row for row in family_rows if row.get("category") == category
            ]
            if (
                family == "spatial_operation_instruction"
                and category == "spatial_relative_reference"
            ):
                selected.extend(
                    _weighted_operation_relative_prefix(category_rows, target)
                )
            elif (
                family == "spatial_operation_instruction"
                and category == "spatial_distance_reference"
            ):
                selected.extend(
                    _weighted_operation_distance_prefix(category_rows, target)
                )
            else:
                selected.extend(_diverse_prefix(category_rows, target))

        # A visual refusal in one category may be replaced by a distinct, already
        # validated reserve from another category, within the published maxima.
        selected_ids = {row["slot_id"] for row in selected}
        while len(selected) < 6:
            added = False
            for row in family_rows:
                if row["slot_id"] in selected_ids:
                    continue
                category = str(row.get("category"))
                maximum = _DELIVERY_MAXIMA[family].get(category, 0)
                if sum(item.get("category") == category for item in selected) >= maximum:
                    continue
                selected.append(row)
                selected_ids.add(row["slot_id"])
                added = True
                if len(selected) >= 6:
                    break
            if not added:
                break
        delivered.extend(selected[:6])

    delivered_ids = {row["slot_id"] for row in delivered}
    reserve = [row for row in validated if row["slot_id"] not in delivered_ids]
    counts = {
        "delivered_operation": sum(
            row.get("task_family") == "spatial_operation_instruction"
            for row in delivered
        ),
        "delivered_scene": sum(
            row.get("task_family") == "spatial_relation_qa" for row in delivered
        ),
    }
    return delivered, reserve, counts


def reconcile_and_validate(
    reply: dict[str, Any],
    candidates: list[dict[str, Any]],
    visual_manifest: dict[str, Any] | None = None,
    *,
    strict_validation: bool = False,
) -> dict[str, Any]:
    """Reconcile a model reply; validate semantics only when explicitly requested.

    Default ``audit_only`` mode trusts the multimodal model.  It does not execute the
    local semantic checker at all: a returned pair is completed unless the model
    itself supplies ``refused_reason``.  Missing, unknown, and duplicate slots remain
    structural reconciliation records rather than semantic judgements.

    ``strict_validation=True`` restores the former hard-filtering behaviour and
    moves completed pairs with error findings to ``rejected_pairs``.
    """
    safe_reply = reply if isinstance(reply, dict) else {}
    audit = (
        _normalise_visual_audit(safe_reply)
        if strict_validation
        else _audit_as_reported(safe_reply)
    )
    if strict_validation:
        blocking_fault_ids = _blocking_fault_instance_ids(
            audit["faults"], visual_manifest
        )
        visual_blocking_fault_ids = _blocking_fault_instance_ids(
            audit["faults"],
            visual_manifest,
            allow_resolvable_visual_faults=True,
        )
    else:
        blocking_fault_ids = set()
        visual_blocking_fault_ids = set()
    by_slot = {row["slot_id"]: row for row in candidates}
    returned: dict[str, dict[str, Any]] = {}
    unknown: list[str] = []
    duplicates: list[str] = []
    raw_pairs = safe_reply.get("pairs")
    if not isinstance(raw_pairs, list):
        raw_pairs = []
    for value in raw_pairs:
        if not isinstance(value, dict):
            unknown.append("<non-object pair>")
            continue
        slot_id = str(value.get("slot_id") or value.get("task_type") or "").strip()
        if slot_id not in by_slot:
            unknown.append(slot_id or "<missing slot_id>")
        elif slot_id in returned:
            duplicates.append(slot_id)
        else:
            returned[slot_id] = _normalise_compact_pair(value, by_slot[slot_id])

    validated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    missing: list[str] = []
    for candidate in candidates:
        slot_id = candidate["slot_id"]
        model_pair = returned.get(slot_id)
        if model_pair is None:
            missing.append(slot_id)
            output = _authoritative_pair(candidate, None)
            output["refused_reason"] = "model_missing_slot"
            output["refusal_stage"] = "model_reconciliation"
            output["findings"] = [_finding("model_missing_slot")]
            refused.append(output)
            continue
        refusal_reason = _as_text(model_pair.get("refused_reason"))
        if refusal_reason:
            output = _authoritative_pair(candidate, model_pair)
            output["refused_reason"] = refusal_reason
            output["refusal_stage"] = "model_visual_check"
            output["validation_disposition"] = "model_refused"
            if strict_validation:
                if _CJK.search(refusal_reason):
                    output["refused_reason"] = "Non-English refusal reason omitted."
                    output["findings"].append(
                        _finding("chinese_text_forbidden", "refused_reason")
                    )
                _validate_refusal(output, model_pair, candidate)
            refused.append(output)
            continue
        if not strict_validation:
            output = _model_accepted_pair(
                candidate, model_pair, visual_manifest, audit
            )
            output["findings"] = _declared_visual_contract_findings(
                candidate, model_pair, audit, visual_manifest
            )
            if any(item["severity"] == ERROR for item in output["findings"]):
                output["validation_disposition"] = "audit_only_contract_rejected"
                rejected.append(output)
            else:
                validated.append(output)
            continue

        output = _authoritative_pair(candidate, model_pair)
        output["refused_reason"] = None
        dynamic = (candidate.get("semantic_contract") or {}).get(
            "generation_mode"
        ) == _VISUAL_GENERATION_MODE
        pair_blocking_fault_ids = (
            visual_blocking_fault_ids if dynamic else blocking_fault_ids
        )
        _validate_visual_contract(
            output, model_pair, candidate, audit, pair_blocking_fault_ids
        )
        _validate_visual_grounding(
            output,
            model_pair,
            candidate,
            audit,
            visual_blocking_fault_ids,
            visual_manifest,
        )
        output["findings"].extend(
            _declared_visual_contract_findings(
                candidate, model_pair, audit, visual_manifest
            )
        )
        _validate_completed(output, model_pair, candidate)
        has_error_findings = any(
            item["severity"] == ERROR for item in output["findings"]
        )
        if has_error_findings:
            output["validation_disposition"] = "strict_rejected"
            rejected.append(output)
        else:
            output["validation_disposition"] = "validated"
            validated.append(output)

    kept, reserve, delivery_counts = _select_delivery(validated)

    return {
        "validation_mode": "strict" if strict_validation else "audit_only",
        "object_inventory_complete": audit["object_inventory_complete"],
        "action_target_audit": audit["action_target_audit"],
        "faults": audit["faults"],
        "unnumbered_objects": audit["unnumbered_objects"],
        "audit_findings": audit["audit_findings"],
        "qa_pairs": kept,
        "reserve_pairs": reserve,
        "rejected_pairs": rejected,
        "refused_pairs": refused,
        "missing_slot_ids": missing,
        "unknown_slot_ids": unknown,
        "duplicate_slot_ids": duplicates,
        "episode_notes": audit["episode_notes"],
        "counts": {
            "requested": len(candidates),
            "kept": len(kept),
            "completed": len(validated) + len(rejected),
            "validated": len(validated) if strict_validation else 0,
            "model_accepted_without_post_validation": sum(
                row.get("validation_disposition")
                == "audit_only_model_accepted"
                for row in validated
            ),
            "completed_with_error_findings": sum(
                any(item.get("severity") == ERROR for item in row.get("findings") or [])
                for row in rejected
            ),
            "reserve": len(reserve),
            **delivery_counts,
            "rejected": len(rejected),
            "refused": len(refused),
            "missing": len(missing),
            "unknown": len(unknown),
            "duplicate": len(duplicates),
        },
    }
