"""Render instructions from the prompt JSON and episode facts from scene data."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from typing import Any

from . import config
from .episode import Episode
from .scene import SceneContext

# Directory keys in the JSON, and the short letter each one is called by in the reply.
CATEGORIES = ("1.a_relation_simple", "1.b_comparison", "1.c_counting")
LETTER = {
    "1.a_relation_simple": "1.a",
    "1.b_comparison": "1.b",
    "1.c_counting": "1.c",
}

# 1.b is the only category defined in terms of comparing distances, so it is the only
# one that gets the distance table. See scene.distance_table for why the tree alone
# will not do.
CATEGORIES_WANTING_DISTANCES = frozenset({"1.b_comparison"})


class PromptError(ValueError):
    """The prompt file is missing, malformed, or internally inconsistent."""


@lru_cache(maxsize=1)
def load_document() -> dict[str, Any]:
    """Read and validate the prompt file.

    Validation is loud on purpose. A missing block does not crash anything -- it
    silently renders a prompt with a hole in it, and the only symptom is worse
    annotations one stage later, by which point the cause is unrecoverable from the
    output.
    """
    path = config.PROMPT_FILE
    if not path.exists():
        raise PromptError(f"prompt file missing: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PromptError(f"{path.name}: not valid JSON -- {exc}") from exc

    for key in ("order", "category_slots", "system", "categories"):
        if key not in doc:
            raise PromptError(f"{path.name}: missing top-level key {key!r}")

    order = list(doc["order"])
    slots = set(doc["category_slots"])
    shared = doc["system"]

    if set(order) - slots != set(shared):
        unfilled = sorted((set(order) - slots) - set(shared))
        unrendered = sorted(set(shared) - set(order))
        raise PromptError(
            f"{path.name}: order and system disagree "
            f"(declared but never supplied={unfilled}, supplied but never "
            f"rendered={unrendered})"
        )
    if set(doc["categories"]) != set(CATEGORIES):
        raise PromptError(
            f"{path.name}: categories {sorted(doc['categories'])} != {list(CATEGORIES)}"
        )
    for name, category in doc["categories"].items():
        if category.get("id") != name:
            raise PromptError(f"{path.name}: category {name!r} has id {category.get('id')!r}")
        if set(category.get("system") or {}) != slots:
            raise PromptError(
                f"{path.name}: category {name!r} must supply exactly {sorted(slots)}"
            )
    return doc


def prompt_sha256() -> str:
    """Which wording produced these sentences, answerable from the artefact alone."""
    return hashlib.sha256(config.PROMPT_FILE.read_bytes()).hexdigest()


def _render_block(value: Any) -> str:
    """A block is prose, a list of lines, or an intro/items/concretely dict."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    if isinstance(value, dict):
        lines: list[str] = []
        intro = value.get("intro")
        if intro:
            lines.append(str(intro).strip())
        for key, item in value.items():
            if key == "intro" or key.startswith("_"):
                continue
            if isinstance(item, list):
                lines.extend(str(sub) for sub in item)
            elif key in ("concretely", "outro"):
                lines.append("")
                lines.append(str(item).strip())
            else:
                lines.append(f"  {key} -- {str(item).strip()}")
        return "\n".join(lines)
    raise PromptError(f"unrenderable block of type {type(value).__name__}")


def render_system(category: str) -> str:
    """The full SYSTEM string for one category: shared blocks plus its own three."""
    if category not in CATEGORIES:
        raise PromptError(f"unknown category {category!r}")
    doc = load_document()
    merged = {**doc["system"], **doc["categories"][category]["system"]}
    for key in doc["order"]:
        if not merged.get(key):
            raise PromptError(f"{category}: block {key!r} is empty")
    text = "\n\n".join(_render_block(merged[key]) for key in doc["order"])
    config.assert_prompt_is_english(text, where=f"prompts.render_system:{category}")
    return text


def render_system_combined(categories: list[str]) -> str:
    """Render one SYSTEM message containing every requested category.

    Shared policy is emitted once.  The three category-specific slots are kept
    together under a labelled section for each category so their guidance, rules,
    and examples remain locally scoped even though the provider sees one request.
    """
    if not categories:
        raise PromptError("combined prompt requires at least one category")
    unknown = [category for category in categories if category not in CATEGORIES]
    if unknown:
        raise PromptError(f"unknown categories {unknown!r}")

    doc = load_document()
    category_slots = list(doc["category_slots"])
    positions = [doc["order"].index(key) for key in category_slots]
    if positions != list(range(min(positions), max(positions) + 1)):
        raise PromptError("category slots must be contiguous for a combined prompt")

    blocks: list[str] = []
    category_block_written = False
    for key in doc["order"]:
        if key in category_slots:
            if category_block_written:
                continue
            for category in categories:
                section = [f"CATEGORY {LETTER[category]} -- {category}"]
                for slot in category_slots:
                    value = doc["categories"][category]["system"].get(slot)
                    if not value:
                        raise PromptError(f"{category}: block {slot!r} is empty")
                    section.append(_render_block(value))
                blocks.append("\n\n".join(section))
            category_block_written = True
            continue

        value = doc["system"].get(key)
        if not value:
            raise PromptError(f"shared block {key!r} is empty")
        blocks.append(_render_block(value))

    text = "\n\n".join(blocks)
    config.assert_prompt_is_english(text, where="prompts.render_system_combined")
    return text


def render_user(
    episode: Episode,
    scene: SceneContext,
    category: str,
    slot_ids: list[str],
    *,
    with_distances: bool = True,
    already_written: list[dict[str, Any]] | None = None,
) -> str:
    """The data half of one call. Facts only -- see the module docstring.

    ``already_written`` carries the pairs produced for this same episode by earlier
    calls. It is here because each category is a separate call, so without it the
    model writing 1.b cannot know what it wrote for 1.a and the `pairs_must_differ`
    rule would be unsatisfiable -- an instruction to avoid repeating something the
    reader has never seen. The rule lives in the JSON; this is the evidence it needs.
    """
    lines = [
        "ORIGINAL INSTRUCTION:",
        # repr, so an empty or whitespace-only instruction is visible rather than
        # silently rendering as a blank line.
        f"  {episode.instruction!r}",
        "",
        "OBJECTS:",
    ]
    for entry in scene.numbering.entries:
        notes = []
        if entry["tag"] in scene.duplicate_tags:
            notes.append("more than one of this kind is visible")
        if not entry["visible_at_reference"]:
            notes.append("not visible in the BEFORE frames")
        suffix = f"  <- {'; '.join(notes)}" if notes else ""
        lines.append(f"  ({entry['tag']}) {entry['label']}{suffix}")

    lines += ["", "SCENE GRAPH, BEFORE the manipulation:", scene.tree_text]

    if with_distances and category in CATEGORIES_WANTING_DISTANCES and scene.distances:
        lines += ["", "CENTRE-TO-CENTRE DISTANCES, BEFORE the manipulation (metres):"]
        for row in scene.distances:
            pairs = ", ".join(
                f"({other['tag']}) {other['distance_m']:.2f}" for other in row["to"]
            )
            lines.append(f"  ({row['tag']}) {row['label']} -> {pairs}")

    if already_written:
        lines += ["", "ALREADY WRITTEN FOR THIS SCENE:"]
        for pair in already_written:
            lines.append(f"  [{pair['slot_id']}] {pair['question_en']}")

    lines += ["", f"PAIRS: {', '.join(slot_ids)}"]

    text = "\n".join(lines)
    config.assert_prompt_is_english(text, where=f"prompts.render_user:{episode.idx}")
    return text


def render_user_combined(
    episode: Episode,
    scene: SceneContext,
    categories: list[str],
    slot_ids: list[str],
    *,
    with_distances: bool = True,
) -> str:
    """Render episode facts once for a request spanning several categories."""
    if not categories:
        raise PromptError("combined user message requires at least one category")
    unknown = [category for category in categories if category not in CATEGORIES]
    if unknown:
        raise PromptError(f"unknown categories {unknown!r}")

    # Reuse the data-only renderer. Selecting 1.b here only controls whether its
    # centre-distance evidence is included; all requested slot ids are emitted
    # together and no ALREADY WRITTEN section is needed because the model writes
    # every pair in this same reply.
    distance_category = next(
        (category for category in categories if category in CATEGORIES_WANTING_DISTANCES),
        categories[0],
    )
    return render_user(
        episode,
        scene,
        distance_category,
        slot_ids,
        with_distances=with_distances,
        already_written=None,
    )


def applicable_categories(scene: SceneContext) -> list[str]:
    """Offer every category so visual groups can span several instance labels."""
    return list(CATEGORIES)
