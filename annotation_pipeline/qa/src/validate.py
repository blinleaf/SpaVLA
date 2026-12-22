"""Validate the structure of an annotated question and answer.

The checks cover text and schema constraints. Assessing object identity,
visual ambiguity, and preservation of intent requires the source scene.
"""

from __future__ import annotations

import difflib
import re
from typing import Any, NamedTuple

ERROR = "error"
WARN = "warn"


class Finding(NamedTuple):
    code: str
    severity: str
    detail: str


REFERENCE_MODES = ("disambiguating", "descriptive", "locating", "region")

# Unlisted verbs are warnings because valid instructions can use new verbs.
ANSWER_VERBS = frozenset("""
    pick put place grasp take move push pull lift drop set close open fold reach
    touch insert transfer return hand slide press pour hold release lower raise
    grab carry shift rotate turn flip stack remove
""".split())

# `answer_forbidden.concretely`, the full ban list.
BANNED_OPENERS = ("okay", "ok", "sure", "certainly", "understood", "alright", "well")
BANNED_ANYWHERE = (
    r"\bbecause\b", r"\bsince\b", r"\brather than\b", r"\binstead of\b",
    r"\bthere is\b", r"\bthere are\b", r"\bthe target is\b", r"is the one that",
)

# `never_name_medium`.
MEDIUM_PHRASES = (
    r"in the photograph", r"in the picture", r"in the image", r"as you see it",
    r"in the frame", r"on screen", r"in this photo",
)

# Present in all three `category_guidance` blocks: "There is no observer in these
# sentences."
OBSERVER_PHRASES = (
    r"from where you are", r"as you look at it", r"from your point of view",
    r"from your perspective", r"where you stand", r"facing you",
)

# `absolute_rules` item 7: never a raw instance id, a raw relation token, or an
# object number. The relation pattern matches only tokens carrying an underscore, so
# the ordinary English words "above", "near", "in" and "on" are untouched.
RAW_INSTANCE_ID = re.compile(r"\b[a-z][a-z]*(?:_[a-z]+)*_\d{2}\b")
RAW_RELATION_TOKEN = re.compile(
    r"\b(?:left_of|right_of|in_front_of|behind_of|aligned_[xyz]|occluded_by"
    r"|is_on|supports_|contains_|near_|far_)\w*\b"
)
OBJECT_NUMBER = re.compile(r"\(\s*\d+\s*\)")

# Rule A1 ("never write a measurement into the sentence") and B5 ("do not state the
# measured distances"). The 0904 annotation states no distances at all.
DISTANCE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:cm\b|centimet\w*|mm\b|millimet\w*|\bm\b|met(?:er|re)s?\b|inch\w*)",
    re.I,
)

CJK = re.compile(r"[㐀-鿿豈-﫿　-〿＀-￯]")

# `disambiguation_principle`: the question must carry a spatial constraint at all.
SPATIAL_VOCAB = (
    "left of", "right of", "in front of", "behind", "above", "on top of", "below",
    "nearest", "closest", "farthest", "furthest", "nearer", "farther", "further",
    "between", "edge of", "counting", "first", "second", "third", "fourth", "last",
    "next to", "beside", "inside", " in the ", " on the ", "middle", "corner",
)

# `reference_modes` / A3: a direction word must say what it is measured from.
BARE_DIRECTION = re.compile(
    r"\b(?:on|at|to) the (left|right|front|back|near|far)\b(?!\s+(?:of|edge|side|-hand))",
    re.I,
)

ORDINALS = re.compile(r"\b(?:first|second|third|fourth|fifth|last|1st|2nd|3rd|4th)\b", re.I)
COUNT_DIRECTIONS = (
    "from left to right", "from right to left", "from the left", "from the right",
    "from the top", "from the bottom", "edge nearest", "far edge", "nearest to",
    "farthest from", "furthest from", "from nearest", "from farthest",
)
SUPERLATIVES = re.compile(r"\b(?:nearest|closest|farthest|furthest)\b", re.I)
TRAJECTORY = re.compile(
    r"\b(?:upward|downward|backward|forward|leftward|rightward|upwards|downwards)\b", re.I
)

# Sentence-similarity thresholds.
#
# `answer_echoes_question` runs at two levels. The upper one is an ERROR because a
# near-verbatim restatement is not a borderline pair, it is a non-answer: ep455 of the
# 0904-output-v2 run returned "Move the blue cloth onto the right side of the stove."
# and "I'll move the blue cloth onto the right side of the stove." -- a 0.97 match --
# and it was delivered, because the only check standing in front of it was a warning.
# Below that, a legitimate short answer over a short question can score high by
# accident, so the band stays a warning and a human decides.
ECHO_ERROR_RATIO = 0.92        # near-verbatim -- `resolve_not_echo`
ECHO_RATIO = 0.75              # answer vs question -- `resolve_not_echo`
INSTRUCTION_ECHO_RATIO = 0.80  # question vs the original -- `absolute_rules` 2


def _similar(a: str, b: str) -> float:
    """Normalised similarity, punctuation and case ignored."""
    def norm(text: str) -> str:
        return re.sub(r"\W+", " ", (text or "").lower()).strip()

    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def _sentences(text: str) -> int:
    """Count terminal punctuation, ignoring the dot inside a decimal or an abbrev."""
    return len(re.findall(r"[.!?](?:\s|$)", text.strip()))


def _first_word(text: str) -> str:
    match = re.match(r"\s*([A-Za-z']+)", text)
    return match.group(1).lower() if match else ""


def check_pair(pair: dict[str, Any], ctx: dict[str, Any]) -> list[Finding]:
    """All findings for one pair. ``ctx`` carries ``slot_ids`` and ``letter``."""
    out: list[Finding] = []

    def err(code: str, detail: str = "") -> None:
        out.append(Finding(code, ERROR, detail))

    def warn(code: str, detail: str = "") -> None:
        out.append(Finding(code, WARN, detail))

    slot_id = pair.get("slot_id")
    if slot_id not in ctx.get("slot_ids", ()):
        err("unknown_slot_id", f"{slot_id!r} was not requested")

    mode = pair.get("reference_mode")
    if mode not in REFERENCE_MODES:
        err("bad_reference_mode", f"{mode!r} not in {REFERENCE_MODES}")

    question = (pair.get("question_en") or "").strip()
    answer = (pair.get("answer_en") or "").strip()
    refused = (pair.get("refused_reason") or "").strip()

    # `output_format`: refused_reason is non-null exactly when both texts are null.
    # A half-refusal -- a question written and the answer left null -- is an error,
    # not a partial success: nothing downstream can use it and nothing can tell it
    # from a truncated reply.
    if refused:
        if question or answer:
            err("null_inconsistent", "refused_reason set but a text is present")
        return out
    if not question:
        err("empty_question")
    if not answer:
        err("empty_answer")
    if not question or not answer:
        return out

    # --- the answer, per `answer_rule` and `answer_forbidden` -----------------
    if _sentences(answer) > 1:
        err("answer_not_one_sentence", answer)

    first = _first_word(answer)
    if first in BANNED_OPENERS:
        err("answer_banned_word", f"opens with {first!r}")
    for pattern in BANNED_ANYWHERE:
        if re.search(pattern, answer, re.I):
            err("answer_banned_word", pattern.strip("\\b"))
            break

    lowered = answer.lower()
    # "I'll" is one word, "I will" is two -- the earlier version stripped one token in
    # both cases and so read the verb of "I will put ..." as "will", warning on three
    # perfectly good answers in the first live run.
    if lowered.startswith("i'll "):
        opener_ok = _first_word(lowered[5:]) in ANSWER_VERBS
    elif lowered.startswith("i will "):
        opener_ok = _first_word(lowered[7:]) in ANSWER_VERBS
    else:
        opener_ok = first in ANSWER_VERBS
    if not opener_ok:
        warn("answer_bad_opener", f"starts {answer.split('.')[0][:40]!r}")

    # --- both sides ----------------------------------------------------------
    for field_name, text in (("question", question), ("answer", answer)):
        for pattern in MEDIUM_PHRASES:
            if re.search(pattern, text, re.I):
                err("names_the_medium", f"{field_name}: {pattern}")
        for pattern in OBSERVER_PHRASES:
            if re.search(pattern, text, re.I):
                err("places_an_observer", f"{field_name}: {pattern}")
        if match := RAW_INSTANCE_ID.search(text):
            err("raw_instance_id", f"{field_name}: {match.group()}")
        if match := RAW_RELATION_TOKEN.search(text):
            err("raw_relation_token", f"{field_name}: {match.group()}")
        if match := OBJECT_NUMBER.search(text):
            err("object_number_in_text", f"{field_name}: {match.group()}")
        if match := DISTANCE.search(text):
            err("states_a_distance", f"{field_name}: {match.group()}")
        if CJK.search(text):
            err("non_english", field_name)

    # --- warnings ------------------------------------------------------------
    q_low = f" {question.lower()} "
    if not any(word in q_low for word in SPATIAL_VOCAB):
        warn("no_spatial_phrase", question)
    if match := BARE_DIRECTION.search(question):
        warn("bare_direction_word", match.group())
    if ORDINALS.search(question) and not any(d in q_low for d in COUNT_DIRECTIONS):
        warn("ordinal_without_direction", question)
    if "from the front" in q_low or "from the back" in q_low:
        # 1.c guidance: "in this dataset 'in front of' means FARTHER from the robot,
        # so 'from the front' would be read as starting at the FAR edge".
        warn("counting_from_the_front", question)
    if match := SUPERLATIVES.search(question):
        # B1 wants the reference object stated. "nearest TO the pot", "farthest FROM
        # the pot" and the bare-transitive "nearest the pot" all state it; only a
        # dangling "the nearest object" does not.
        tail = question[match.end():].lstrip().lower()
        stated = (
            tail.startswith(("to ", "from ", "the ", "a ", "an ", "its ", "it,"))
            or " to " in tail[:60]
            or " from " in tail[:60]
        )
        if not stated:
            warn("superlative_without_reference", question)
    if len(TRAJECTORY.findall(answer)) >= 2:
        warn("trajectory_narration", answer)

    # `resolve_not_echo`: "Do not repeat the question's referring expression back."
    # Measured as similarity between the two whole sentences, not as shared vocabulary.
    # The first live run showed why: a vocabulary check fired on 17 of 27 pairs, almost
    # all of them legitimately repeating the DESTINATION (which `resolve_not_echo`
    # explicitly permits), while missing the 7 pairs whose answer was a near-verbatim
    # restatement of the question -- the actual failure it exists to catch.
    if _similar(question, answer) > ECHO_RATIO:
        ratio = _similar(question, answer)
        report = err if ratio > ECHO_ERROR_RATIO else warn
        report("answer_echoes_question", f"similarity {ratio:.2f}")

    # `absolute_rules` 2: "The question must say something the ORIGINAL INSTRUCTION
    # does not." A rewrite that only re-orders the original leaves nothing to resolve.
    original = ctx.get("original_instruction") or ""
    if original and _similar(question, original) > INSTRUCTION_ECHO_RATIO:
        warn(
            "question_echoes_instruction",
            f"similarity {_similar(question, original):.2f} to the original",
        )

    words = len((pair.get("disambiguation") or "").split())
    if words > 20:
        warn("disambiguation_too_long", f"{words} words")

    return out


def worst(findings: list[Finding]) -> str:
    """``error`` if any finding is fatal, else ``warn``, else ``ok``."""
    if any(f.severity == ERROR for f in findings):
        return ERROR
    return WARN if findings else "ok"


def check_episode(pairs: list[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
    """Findings for every pair, plus the cross-pair duplicate-question check."""
    seen: dict[str, str] = {}
    result: dict[str, list[Finding]] = {}
    for pair in pairs:
        findings = check_pair(pair, ctx)
        key = re.sub(r"\W+", " ", (pair.get("question_en") or "").lower()).strip()
        if key and key in seen:
            findings.append(
                Finding("duplicate_question", WARN, f"same as {seen[key]}")
            )
        elif key:
            seen[key] = str(pair.get("slot_id"))
        result[str(pair.get("slot_id"))] = findings
    return result
