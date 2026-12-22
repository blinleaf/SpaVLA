"""Deterministic object prompts for large-scale robot task instructions."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple


_RELATION = re.compile(
    r"\b(?:and\s+(?:then\s+)?(?:place|put|move)(?:\s+it)?|"
    r"on\s+top\s+of|next\s+to|in\s+front\s+of|"
    r"from|into|inside|onto|near|under|over|behind|within|to|in|on)\b",
    flags=re.IGNORECASE,
)
_LEADING_ACTION = re.compile(
    r"^(?:please\s+)?(?:pick\s+up|pick|place|put|move|bring|take|grab|"
    r"lift|drop|insert|remove|open|close|push|pull|slide|fold|unfold|"
    r"turn|rotate|stack|set|knock)\s+",
    flags=re.IGNORECASE,
)
_LEADING_FILLER = re.compile(
    r"^(?:(?:the|a|an|some|it|them)\s+)+", flags=re.IGNORECASE,
)
_LOCATION_WRAPPER = re.compile(
    r"^(?:the\s+)?(?:left|right|front|back|middle|top|bottom)\s+"
    r"side\s+of\s+(?:the\s+)?(.+)$",
    flags=re.IGNORECASE,
)
_NON_OBJECT = {
    "it", "them", "there", "here", "left", "right", "front", "back",
}
_TRAILING_STATE = re.compile(
    r"\s+(?:upright|upside\s+down|flat|overturned)$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedFractalInstruction:
    """Slots from Fractal's finite, corpus-verified imperative grammar."""

    family: str
    target: Optional[str]
    references: Tuple[str, ...]
    slots: Dict[str, str]


@dataclass(frozen=True)
class FractalInteractionTargetResolution:
    """Auditable reconciliation of language and the auxiliary object list."""

    resolved_target: Optional[str]
    task_target: Optional[str]
    object_list_target: Optional[str]
    grammar_family: str
    alias_compatible: bool
    reason: str


@dataclass(frozen=True)
class DROIDInstructionObjects:
    """Deterministic object slots from a DROID imperative instruction."""

    primary_target: Optional[str]
    operated_targets: Tuple[str, ...]
    references: Tuple[str, ...]
    objects: Tuple[str, ...]
    action_clauses: Tuple[Dict[str, str], ...]
    status: str


_FRACTAL_PATTERNS = (
    (
        "pick_from_place_counter",
        re.compile(
            r"^pick (?P<target>.+?) from (?P<source>.+?) "
            r"and place on (?P<destination>counter)$"
        ),
        ("source", "destination"),
    ),
    (
        "move_near",
        re.compile(r"^move (?P<target>.+?) near (?P<reference>.+)$"),
        ("reference",),
    ),
    (
        "pick_from",
        re.compile(r"^pick (?P<target>.+?) from (?P<source>.+)$"),
        ("source",),
    ),
    (
        "place_into",
        re.compile(r"^place (?P<target>.+?) into (?P<destination>.+)$"),
        ("destination",),
    ),
    (
        "place_upright",
        re.compile(r"^place (?P<target>.+?) upright$"),
        (),
    ),
    (
        "knock_over",
        re.compile(r"^knock (?P<target>.+?) over$"),
        (),
    ),
    (
        "articulated_open_close",
        re.compile(r"^(?P<action>open|close) (?P<target>.+)$"),
        (),
    ),
    (
        "pick",
        re.compile(r"^pick (?P<target>.+)$"),
        (),
    ),
)

_FRACTAL_COLOR_TOKENS = {
    "black", "blue", "brown", "gray", "green", "grey", "orange",
    "pink", "purple", "red", "silver", "white", "yellow",
}
_FRACTAL_VISUAL_HEAD_ALIASES = {
    "apple": {"apple", "fruit"},
    "bag": {"bag", "package", "packet", "wrapper"},
    "banana": {"banana", "fruit", "peel", "piece"},
    "bottle": {"bottle"},
    "bowl": {"bowl"},
    "can": {"can"},
    "door": {"door"},
    "drawer": {"drawer"},
    "sponge": {"pad", "sponge"},
}


def _normalize_fractal_instruction(value: Optional[str]) -> str:
    return " ".join(str(value or "").strip().lower().split())


def parse_fractal_instruction(
    value: Optional[str],
) -> ParsedFractalInstruction:
    """Parse every non-empty Fractal task without an LLM or fuzzy split."""
    instruction = _normalize_fractal_instruction(value)
    for family, pattern, reference_keys in _FRACTAL_PATTERNS:
        match = pattern.fullmatch(instruction)
        if match is None:
            continue
        slots = {
            key: _normalize_fractal_instruction(item)
            for key, item in match.groupdict().items()
            if item is not None
        }
        return ParsedFractalInstruction(
            family=family,
            target=slots.get("target"),
            references=tuple(
                slots[key] for key in reference_keys if slots.get(key)
            ),
            slots=slots,
        )
    return ParsedFractalInstruction(
        family="unmatched", target=None, references=(), slots={},
    )


def _fractal_semantic_tokens(value: Optional[str]) -> List[str]:
    tokens = []
    for token in re.findall(r"[a-z0-9]+", str(value or "").lower()):
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and not token.endswith("ss") and len(token) > 3:
            token = token[:-1]
        tokens.append(token)
    return tokens


def fractal_interaction_alias_compatible(
    task_target: Optional[str],
    object_list_target: Optional[str],
) -> bool:
    """Whether an object-list phrase is a safe visual alias for task target.

    Fractal's object list often replaces product language with appearance
    language (``coke can`` -> ``red soda can``).  It also contains genuine
    target errors (``close bottom drawer`` -> ``white bowl``).  Compatibility
    is therefore limited to shared lexical identity or one of the 28 corpus
    target categories; it never treats an arbitrary object-list value as the
    operated target.
    """
    task_tokens = _fractal_semantic_tokens(task_target)
    visual_tokens = _fractal_semantic_tokens(object_list_target)
    task_set, visual_set = set(task_tokens), set(visual_tokens)
    if not task_set or not visual_set:
        return False
    if task_set.issubset(visual_set) or visual_set.issubset(task_set):
        return True

    # A literal colour in the task is part of the identity contract.  Missing
    # colour in an appearance label is allowed, but a contradictory colour is
    # not.  Bare ``orange`` is the fruit/category noun, not a colour modifier.
    task_colors = task_set & _FRACTAL_COLOR_TOKENS
    visual_colors = visual_set & _FRACTAL_COLOR_TOKENS
    if (
        _normalize_fractal_instruction(task_target) != "orange"
        and task_colors and visual_colors
        and task_colors.isdisjoint(visual_colors)
    ):
        return False

    if "rxbar" in task_set:
        allowed_heads = {
            "bar", "blueberry", "chocolate", "package", "packet",
            "rxbar", "snack", "wrapper",
        }
    elif _normalize_fractal_instruction(task_target) == "orange":
        allowed_heads = {"ball", "fruit", "orange", "sphere"}
    else:
        allowed_heads = _FRACTAL_VISUAL_HEAD_ALIASES.get(
            task_tokens[-1], {task_tokens[-1]},
        )
    return bool(visual_set & allowed_heads)


def resolve_fractal_interaction_target(
    task_instruction: Optional[str],
    object_list_target: Optional[str],
) -> FractalInteractionTargetResolution:
    """Use fixed task grammar to correct incompatible object-list targets."""
    parsed = parse_fractal_instruction(task_instruction)
    listed = str(object_list_target or "").strip() or None
    if parsed.target is None:
        return FractalInteractionTargetResolution(
            resolved_target=listed,
            task_target=None,
            object_list_target=listed,
            grammar_family=parsed.family,
            alias_compatible=False,
            reason="task_grammar_unmatched",
        )
    if listed is None:
        return FractalInteractionTargetResolution(
            resolved_target=parsed.target,
            task_target=parsed.target,
            object_list_target=None,
            grammar_family=parsed.family,
            alias_compatible=False,
            reason="task_grammar_filled_missing_object_list_target",
        )
    compatible = fractal_interaction_alias_compatible(parsed.target, listed)
    return FractalInteractionTargetResolution(
        resolved_target=listed if compatible else parsed.target,
        task_target=parsed.target,
        object_list_target=listed,
        grammar_family=parsed.family,
        alias_compatible=compatible,
        reason=(
            "object_list_visual_alias_compatible"
            if compatible
            else "task_grammar_overrode_incompatible_object_list_target"
        ),
    )


def infer_object_prompts_from_instruction(
    instruction: Optional[str],
    *,
    max_objects: int = 6,
) -> List[str]:
    """Extract ordered noun-like phrases without an LLM/model call.

    OXE task strings are imperative and relation-delimited.  Splitting at
    those relations preserves target/reference noun phrases and gives a
    deterministic fallback suitable for 132k-episode production.
    """
    text = re.sub(r"[^a-zA-Z0-9_-]+", " ", str(instruction or "")).strip()
    if not text:
        return []
    phrases = _RELATION.split(text)
    output: List[str] = []
    seen = set()
    for phrase in phrases:
        value = re.sub(r"\s+", " ", phrase).strip().lower()
        value = _LEADING_ACTION.sub("", value)
        value = _LEADING_FILLER.sub("", value).strip()
        # Task-level pose goals describe the operated object's final state;
        # they are not part of the semantic label sent to SAM3.1.
        value = _TRAILING_STATE.sub("", value).strip()
        wrapped = _LOCATION_WRAPPER.match(value)
        if wrapped:
            value = wrapped.group(1).strip()
        value = re.sub(r"^(?:and|then)\s+", "", value).strip()
        value = re.sub(r"\s+(?:and|then)$", "", value).strip()
        if not value or value in _NON_OBJECT or len(value) < 2:
            continue
        # Very long fragments are usually an unsplit location clause. Keep the
        # final concrete phrase, which is the reference object in OXE tasks.
        tokens = value.split()
        if len(tokens) > 6:
            value = " ".join(tokens[-4:])
        key = value.casefold()
        if key in seen:
            continue
        seen.add(key)
        output.append(value)
        if len(output) >= max(1, int(max_objects)):
            break
    return output


_DROID_ACTION = re.compile(
    r"\b(?P<action>pick\s+up|turn\s+on|turn\s+off|switch\s+on|"
    r"switch\s+off|roll\s+out|rip\s+off|switch|pick|get|grab|take|lift|drop|"
    r"insert|remove|open|close|push|pull|slide|fold|unfold|rotate|turnover|"
    r"turn|move|place|pace|put|pus|bring|stack|unstack|set|knock|hang|"
    r"unhang|wrap|unwrap|pour|wipe|sweep|press|flip|cover|uncover|use|uss|"
    r"transfer|shift|straighten|align|arrange|rearrange|organize|separate|"
    r"twist|plug|stir|scoop|lay|draw|empty|stretch|spread|release|unwind|"
    r"wind|clean|roll|position|spell|make|create|iron|coil|uncoil|click|"
    r"pile|spray|flick|point|unravel|throw|build|tap|replace|tip|untie|"
    r"spill|touch|dial|hook|tilt|swap|fix|screw|unscrew|spoon|secure|"
    r"raise|adjust|retrieve|face|attach|rest|form|untangle|untwist|add|loop|mix|"
    r"squeeze|spin|change|center|gather|shake|fit)\b",
    flags=re.IGNORECASE,
)
_DROID_RELATION = re.compile(
    r"\b(?P<relation>out\s+of|on\s+top\s+of|in\s+front\s+of|"
    r"to\s+the\s+left\s+of|to\s+the\s+right\s+of|next\s+to|"
    r"inside|into|onto|under|over|behind|within|near|from|through|"
    r"around|against|using|with|along|across|off|in|on|to)\b",
    flags=re.IGNORECASE,
)
_DROID_PRONOUNS = {"it", "them", "this", "that", "one", "ones"}
_DROID_ARTICULATED_ENCLOSURE_WORDS = {
    "cabinet", "cupboard", "dishwasher", "door", "drawer", "fridge",
    "locker", "microwave", "oven", "refrigerator",
}
_DROID_NON_OBJECT_GOAL_WORDS = {
    "up", "down", "out", "open", "closed", "upright", "flat",
    "closer", "away", "together", "apart", "once", "twice",
}
_DROID_TRAILING_MOTION = re.compile(
    r"(?:\s+(?:slightly|a\s+bit|a\s+little|all\s+the\s+way))*"
    r"\s+(?:upside\s+down|right\s+side\s+up|face\s+down|face\s+up|"
    r"forward|backward|forwards|backwards|left|right|up|down|"
    r"upwards|downwards|clockwise|counterclockwise|counter-clockwise)$",
    flags=re.IGNORECASE,
)
_DROID_TRAILING_GOAL_STATE = re.compile(
    r"\s+(?:vertically\s+upright|upright|flat|overturned|closer|away|"
    r"together|apart|closed|open|respectively|side\s+by\s+side|"
    r"one\s+at\s+a\s+time|one\s+by\s+one|once|twice|three\s+times|"
    r"four\s+times(?:\s+over)?)$",
    flags=re.IGNORECASE,
)
_DROID_SUBORDINATE_GOAL = re.compile(
    r"\b(?:until|so\s+that|where|which\s+is|that\s+is|that\s+are|"
    r"containing)\b",
    flags=re.IGNORECASE,
)


def _clean_droid_object_phrase(value: str) -> Optional[str]:
    value = re.sub(r"[^a-zA-Z0-9_-]+", " ", value).strip().lower()
    # Result-state and subordinate goal clauses describe *how/where* the
    # object should end up; they are not part of its visual category.  Cutting
    # these before prompt construction prevents labels such as
    # ``left pillow upside`` and ``bowl until it touches the cup``.
    value = _DROID_SUBORDINATE_GOAL.split(value, maxsplit=1)[0].strip()
    value = re.sub(r"^(?:and|then|and then)\s+", "", value)
    value = _LEADING_FILLER.sub("", value).strip()
    value = re.sub(r"^(?:up|down|out|open|closed)\s+", "", value).strip()
    value = re.sub(r"^(?:position|place)\s+of\s+", "", value).strip()
    value = _LEADING_FILLER.sub("", value).strip()
    value = re.sub(r"\s+(?:and|then)$", "", value).strip()
    while value:
        previous = value
        value = _DROID_TRAILING_GOAL_STATE.sub("", value).strip()
        value = _DROID_TRAILING_MOTION.sub("", value).strip()
        if value == previous:
            break
    value = re.sub(r"\s+(?:stand|standing)$", "", value).strip()
    value = re.sub(
        r"\s+(?:slightly|a\s+bit|a\s+little|carefully|gently|correctly)$",
        "",
        value,
    ).strip()
    if (
        not value
        or value in _DROID_PRONOUNS
        or value in _NON_OBJECT
        or value in _DROID_NON_OBJECT_GOAL_WORDS
    ):
        return None
    tokens = value.split()
    # A long fragment generally includes a missed adverbial clause. Preserve
    # its leading direct-object phrase instead of its final direction word.
    if len(tokens) > 7:
        tokens = tokens[:7]
    value = " ".join(tokens)
    return value if len(value) >= 2 else None


def parse_droid_instruction(
    instruction: Optional[str],
    *,
    max_objects: int = 8,
) -> DROIDInstructionObjects:
    """Parse DROID's diverse but imperative language without an LLM.

    Every action span contributes a direct object. Relation spans contribute
    spatial/container references. Pronouns resolve to the most recent explicit
    target but are never sent to SAM as labels. Ambiguous or empty language is
    rejected by the formal caller instead of falling back to generic objects.
    """

    text = " ".join(str(instruction or "").strip().split())
    if re.fullmatch(
        r"(?:no|not)\s+(?:action|movement)\.?", text, flags=re.IGNORECASE
    ):
        return DROIDInstructionObjects(
            primary_target=None,
            operated_targets=(),
            references=(),
            objects=(),
            action_clauses=(),
            status="no_action",
        )
    matches = []
    for candidate in _DROID_ACTION.finditer(text):
        # An action-shaped noun inside the current direct object ("open the
        # right tap", "change the position") is not a second action. Genuine
        # subsequent actions are introduced by punctuation, and/then, or an
        # infinitive "to" ("use the spoon to scoop").
        if matches:
            linker = text[matches[-1].end():candidate.start()].lower()
            # Several action words are also reference nouns/adjectives:
            # ``scoop``, ``open drawer``, ``center`` and ``press``. A colour
            # or object list earlier in the span may contain commas/``and``,
            # so the generic compound-action test below cannot use those old
            # delimiters to reinterpret a token immediately after
            # ``<relation> the``. This exact determiner-bound construction is
            # a reference; genuine infinitives such as ``use ... to scoop``
            # and later clauses such as ``then open it`` remain actions.
            if re.search(
                r"\b(?:out\s+of|on\s+top\s+of|in\s+front\s+of|"
                r"to\s+the\s+left\s+of|to\s+the\s+right\s+of|"
                r"next\s+to|inside|into|onto|under|over|behind|within|"
                r"near|from|through|around|against|using|with|along|"
                r"across|off|in|on|to)\s+(?:a|an|the)\s*$",
                linker,
            ):
                continue
            if not re.search(r"[,;:]|\b(?:and|then|to)\b", linker):
                continue
            if (
                candidate.group("action").lower() == "face"
                and matches[-1].group("action").lower() in {"change", "position"}
                and re.search(r"\bto\s*$", linker)
            ):
                continue
        matches.append(candidate)
    if not text or not matches:
        return DROIDInstructionObjects(
            primary_target=None,
            operated_targets=(),
            references=(),
            objects=(),
            action_clauses=(),
            status="unmatched",
        )

    operated: List[str] = []
    references: List[str] = []
    clauses: List[Dict[str, str]] = []
    most_recent_target: Optional[str] = None
    for match_index, match in enumerate(matches):
        start = match.end()
        stop = (
            matches[match_index + 1].start()
            if match_index + 1 < len(matches) else len(text)
        )
        span = text[start:stop]
        span = re.sub(r"^[\s,;:.]+|[\s,;:.]+$", "", span)
        relation_matches = list(_DROID_RELATION.finditer(span))
        direct_end = relation_matches[0].start() if relation_matches else len(span)
        direct_raw = re.sub(
            r"\b(?:and|then|and then)\s*$", "", span[:direct_end]
        ).strip(" ,;:.")
        direct_tokens = re.sub(
            r"[^a-zA-Z0-9_-]+", " ", direct_raw
        ).strip().lower().split()
        direct_is_pronoun = bool(
            direct_tokens
            and (
                direct_tokens[0] in {"it", "them", "this", "that"}
                or (
                    len(direct_tokens) == 1
                    and direct_tokens[0] in {"one", "ones"}
                )
            )
        )
        action = " ".join(match.group("action").lower().split())
        direct = _clean_droid_object_phrase(direct_raw)
        if direct_is_pronoun:
            # In a compound placement such as "put the block in the drawer
            # and close it", the pronoun belongs to the latest articulated
            # enclosure, not to the block.  Restrict this resolution to
            # explicit open/close actions and a previously named structural
            # reference so ordinary "pick it up" chains keep their historical
            # target.
            structural_reference = None
            if action in {"open", "close"}:
                structural_reference = next((
                    reference for reference in reversed(references)
                    if set(re.findall(
                        r"[a-z0-9]+", reference.lower(),
                    )) & _DROID_ARTICULATED_ENCLOSURE_WORDS
                ), None)
            direct = structural_reference or most_recent_target
            if structural_reference is not None:
                most_recent_target = structural_reference
                if structural_reference not in operated:
                    operated.append(structural_reference)
        elif direct is not None:
            most_recent_target = direct
            if direct not in operated:
                operated.append(direct)

        clause_references: List[str] = []
        clause_reference_relations: List[str] = []
        for relation_index, relation_match in enumerate(relation_matches):
            reference_start = relation_match.end()
            reference_stop = (
                relation_matches[relation_index + 1].start()
                if relation_index + 1 < len(relation_matches) else len(span)
            )
            raw_reference = span[reference_start:reference_stop]
            raw_reference = re.split(
                r"\b(?:and\s+then|and|then)\b", raw_reference,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            reference = _clean_droid_object_phrase(raw_reference)
            if (
                reference is None
                or reference in {"a", "an", "the"}
                or reference == most_recent_target
            ):
                continue
            if reference not in references:
                references.append(reference)
            clause_references.append(reference)
            clause_reference_relations.append(
                f"{relation_match.group('relation').lower()}={reference}"
            )
        clauses.append({
            "action": action,
            "target": direct or "",
            "references": " | ".join(clause_references),
            "reference_relations": " | ".join(
                clause_reference_relations
            ),
        })

    objects = list(dict.fromkeys([*operated, *references]))[:max(1, max_objects)]
    primary = operated[0] if operated else (objects[0] if objects else None)
    return DROIDInstructionObjects(
        primary_target=primary,
        operated_targets=tuple(operated),
        references=tuple(references),
        objects=tuple(objects),
        action_clauses=tuple(clauses),
        status="parsed" if primary else "unmatched",
    )


_DROID_MULTI_OBJECT_QUANTIFIERS = frozenset({
    "all", "both", "each", "multiple", "several", "three", "two",
})
_DROID_OBJECT_DETERMINERS = frozenset({
    "a", "an", "the", "one", *_DROID_MULTI_OBJECT_QUANTIFIERS,
})
_DROID_GENERIC_OBJECT_WORDS = frozenset({
    "content", "contents", "item", "items", "object", "objects",
    "thing", "things",
})


def _droid_semantic_tokens(value: Optional[str]) -> Tuple[str, ...]:
    """Return lightweight singular tokens for deterministic label matching."""

    output = []
    for token in re.findall(r"[a-z0-9]+", str(value or "").lower()):
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif (
            token.endswith("s")
            and not token.endswith(("ss", "us", "is"))
            and len(token) > 3
        ):
            token = token[:-1]
        output.append(token)
    return tuple(output)


def droid_instruction_has_multiple_operated_objects(
    instruction: Optional[str],
) -> bool:
    """Whether language explicitly requires more than one operated object.

    The decision is based on parsed *direct objects*, not arbitrary number
    words elsewhere in the sentence.  Thus ``put the plate between two
    bowls`` remains a one-object task, while ``put two plates in the bowl`` is
    multi-object.  This flag only raises the candidate budget to three; visual
    motion and metric validation are still mandatory for every published
    operated instance.
    """

    parsed = parse_droid_instruction(instruction)
    if len(parsed.operated_targets) >= 2:
        return True
    for target in parsed.operated_targets:
        raw_tokens = set(re.findall(
            r"[a-z0-9]+", str(target or "").lower(),
        ))
        if raw_tokens & _DROID_MULTI_OBJECT_QUANTIFIERS:
            return True
        if re.search(r"\b(?:and|plus)\b", str(target or "").lower()):
            return True
        ordered = re.findall(r"[a-z0-9]+", str(target or "").lower())
        if ordered:
            head = ordered[-1]
            if (
                len(head) > 3
                and head.endswith("s")
                and not head.endswith(("ss", "us", "is"))
            ):
                # A plural direct object (``align the wooden blocks``) raises
                # only the candidate budget.  It does not by itself assign
                # any same-category instance as operated.
                return True
    return False


def droid_instruction_operates_label(
    label: Optional[str],
    instruction: Optional[str],
) -> bool:
    """Match an object-list label to a parsed DROID direct-object phrase.

    This resolves collective phrases without guessing from references:
    ``two cans`` may match both ``copper can`` and ``silver can``, whereas the
    destination ``white bin`` cannot match.  Generic phrases such as ``all
    objects`` intentionally do not assign identities; additional movers then
    need independent temporal evidence.
    """

    label_tokens = tuple(
        token for token in _droid_semantic_tokens(label)
        if token not in _DROID_OBJECT_DETERMINERS
    )
    if not label_tokens:
        return False
    label_set = set(label_tokens)
    label_head = label_tokens[-1]
    parsed = parse_droid_instruction(instruction)
    for target in parsed.operated_targets:
        raw_target_tokens = set(re.findall(
            r"[a-z0-9]+", str(target or "").lower(),
        ))
        target_tokens = tuple(
            token for token in _droid_semantic_tokens(target)
            if token not in _DROID_OBJECT_DETERMINERS
        )
        target_set = set(target_tokens)
        if not target_set or target_set <= _DROID_GENERIC_OBJECT_WORDS:
            continue
        if target_set.issubset(label_set) or label_set.issubset(target_set):
            return True
        collective = bool(
            raw_target_tokens & _DROID_MULTI_OBJECT_QUANTIFIERS
            or re.search(r"\b(?:and|plus)\b", str(target).lower())
        )
        if collective and (
            label_head in target_set
            or (target_tokens and target_tokens[-1] in label_set)
        ):
            return True
        if label_head != target_tokens[-1]:
            continue
        label_modifiers = label_set - {label_head}
        target_modifiers = target_set - {target_tokens[-1]}
        if not target_modifiers or label_modifiers & target_modifiers:
            return True
    return False


def resolve_droid_operated_labels(
    instruction: Optional[str],
    graph_objects: Sequence[str],
    primary_target: Optional[str],
    *,
    maximum_objects: int = 3,
) -> Tuple[str, ...]:
    """Resolve at most three visual operated labels, preserving the primary."""

    primary = str(primary_target or "").strip().lower()
    labels = [primary] if primary else []
    if droid_instruction_has_multiple_operated_objects(instruction):
        labels.extend(
            str(label).strip().lower()
            for label in graph_objects
            if str(label).strip()
            and droid_instruction_operates_label(label, instruction)
        )
    return tuple(dict.fromkeys(labels))[:max(1, int(maximum_objects))]
