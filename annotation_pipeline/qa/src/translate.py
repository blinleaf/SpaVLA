"""Translate completed English annotations into Chinese.

A shared glossary keeps object names consistent across episodes. Translation
can be repeated independently from the saved English annotations.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import config
from .llm import LlmClient

GLOSSARY_SYSTEM = """You build a bilingual glossary of object names for a robot
manipulation dataset.

You are given the English labels of every object that appears across a set of scenes.
Give each one a short, natural Simplified Chinese noun phrase.

Rules:
1. Keep every distinguishing modifier. Colour, material and shape are what tell two
   objects apart in these scenes -- two labels differing only in their colour word must
   not collapse to the same bare noun.
2. Be consistent across the list: the same English head noun gets the same Chinese
   head noun everywhere.
3. Prefer the ordinary Chinese word over a literal morpheme-by-morpheme rendering.
   Translate the object as a Chinese speaker would name it, not as a gloss of each
   English word in turn.
4. No explanations, no pinyin, no English left in the value.

Reply with a single JSON object."""

TRANSLATE_SYSTEM = """You translate robot manipulation instructions and replies from
English into Simplified Chinese.

The English is already final. You are not editing it, not improving it and not
re-deciding which object it refers to -- you are saying the same thing in Chinese.

Rules:
1. Translate faithfully. Never add, drop, merge or re-order an object, a spatial
   relation, or a direction word.
2. Every number and unit must survive exactly. (The 0904 annotation states no
   distances, so this and rule 3 rarely fire; they are kept because an ordinal such
   as "the second one" is still a number that must not drift.) "about 15 cm" is 约15厘米 -- not 15
   厘米左右 with the number changed, and never a different figure.
3. Hedging must match. If the English hedges ("about", "approximately"), the Chinese
   hedges with 约. If the English does NOT hedge, do not add one.
4. Use the GLOSSARY for object names, exactly as written there. If a phrase is not in
   the glossary, translate it naturally.
5. Keep the grammatical mood AND the person, exactly as the English has them.
   A Question is a request or a command to a robot. An Answer is one sentence in one
   of two forms, and you must not convert either into the other:
     - a bare command ("put the pan on the plate.") -> Chinese with no subject;
     - a first-person one ("I'll pick up the apple.") -> 我会… .
   Never add an opener (好的 / 当然 / 明白), never add a reason clause, and never
   introduce a first-person subject the English does not have.
6. Natural Chinese, not word-for-word. No explanations, no notes, no English.
7. If an item is only one multiple-choice letter (A, B, C or D), return that exact
   letter unchanged.
8. Preserve a leading frame selector such as [Frame 0] or [Frame 0 -> Frame 45]
   exactly, including its numbers.

Reply with a single JSON object."""


def _record_labels(record: dict[str, Any]) -> set[str]:
    """Object labels used by either the legacy or V4 record schema."""
    seen: set[str] = set()
    for instance in (record.get("scene") or {}).get("instances") or []:
        label = instance.get("label")
        if isinstance(label, str) and label.strip():
            seen.add(label.strip())
    for instance in (record.get("visual_manifest") or {}).get("numbering") or []:
        label = instance.get("label")
        if isinstance(label, str) and label.strip():
            seen.add(label.strip())
    for instance in record.get("unnumbered_objects") or []:
        label = instance.get("label")
        if isinstance(label, str) and label.strip():
            seen.add(label.strip())
    for bucket in ("qa_pairs", "reserve_pairs", "rejected_pairs", "refused_pairs"):
        for pair in record.get(bucket) or []:
            for field in ("resolved_labels", "landmark_labels"):
                for label in pair.get(field) or []:
                    if isinstance(label, str) and label.strip():
                        seen.add(label.strip())
    return seen


def _labels(records: list[dict[str, Any]]) -> list[str]:
    """Every distinct object label across the run, in a stable order."""
    return sorted(set().union(*(_record_labels(record) for record in records)))


def build_glossary(
    records: list[dict[str, Any]],
    client: LlmClient | None,
    existing: dict[str, Any] | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Translate every object label in the run once, so names cannot drift.

    **Incremental, and keyed on coverage rather than existence.** The first version
    reused any glossary that had entries at all, which meant a glossary built during a
    one-episode smoke test (5 labels) was reused for the full run (69 labels) -- 64
    objects were then translated ad hoc inside their episode's call, and the run came
    back with 金属锅, 金属烹饪锅 and 平底锅 all naming the same pot. The check reported
    0 problems because per-sentence checks cannot see across episodes; only comparing
    the label set against the glossary catches it.

    So: keep every name already agreed (a second pass must not rename an object), ask
    only for the labels missing from it, and merge.
    """
    labels = _labels(records)
    kept: dict[str, str] = {}
    if existing and not force:
        kept = {
            en: zh for en, zh in (existing.get("entries") or {}).items()
            if isinstance(zh, str) and zh.strip()
        }
    wanted = [label for label in labels if label not in kept]

    if client is None or not wanted:
        return {
            "schema": "anno0829_glossary_v1",
            "labels": labels,
            "entries": {en: zh for en, zh in kept.items() if en in labels} or kept,
            "missing": [] if not wanted else wanted,
            "reused": len(kept),
            "added": 0,
            "gpt_stage_ran": False,
        }

    prompt = (
        "Translate each English object label into Simplified Chinese.\n"
        'Reply {"entries": [{"en": "<label>", "zh": "<中文>"}]} '
        "with one entry per label, in the order given.\n\n"
        + "\n".join(f"- {label}" for label in wanted)
    )
    if kept:
        # Show the names already fixed so the new ones are chosen to sit beside them
        # rather than in a different register.
        prompt += (
            "\n\nAlready agreed for this dataset -- match their style, and do not "
            "restate them:\n"
            + "\n".join(f"- {en} = {zh}" for en, zh in sorted(kept.items()))
        )
    answer = client.complete_json(
        system=GLOSSARY_SYSTEM, content=[LlmClient.text_part(prompt)]
    )

    entries = dict(kept)
    added = 0
    for item in answer.get("entries") or []:
        english, chinese = item.get("en"), item.get("zh")
        if not (isinstance(english, str) and isinstance(chinese, str)):
            continue
        english, chinese = english.strip(), chinese.strip()
        if not chinese or english in entries:
            continue
        entries[english] = chinese
        added += 1

    return {
        "schema": "anno0829_glossary_v1",
        "labels": labels,
        "entries": entries,
        "missing": [label for label in labels if label not in entries],
        "reused": len(kept),
        "added": added,
        "model_answer": answer,
        "gpt_stage_ran": True,
    }


def _pending(record: dict[str, Any], *, force: bool) -> list[tuple[int, str, str]]:
    """(pair index, field, English text) for everything still needing Chinese."""
    out: list[tuple[int, str, str]] = []
    for index, pair in enumerate(record.get("qa_pairs") or []):
        for field in ("question", "answer", "rationale"):
            english = pair.get(f"{field}_en")
            if not isinstance(english, str) or not english.strip():
                continue
            existing = pair.get(f"{field}_zh")
            if not force and isinstance(existing, str) and existing.strip():
                continue
            out.append((index, field, english))
        existing_options = pair.get("options_zh")
        for option_index, english in enumerate(pair.get("options_en") or []):
            if not isinstance(english, str) or not english.strip():
                continue
            if (
                not force
                and isinstance(existing_options, list)
                and option_index < len(existing_options)
                and isinstance(existing_options[option_index], str)
                and existing_options[option_index].strip()
            ):
                continue
            out.append((index, f"option:{option_index}", english))
    return out


def _episode_glossary(
    record: dict[str, Any], glossary: dict[str, Any]
) -> dict[str, str]:
    """The glossary rows for objects this episode actually contains."""
    entries = glossary.get("entries") or {}
    labels = _record_labels(record)
    return {en: zh for en, zh in entries.items() if en in labels}


def translate_record(
    record: dict[str, Any],
    glossary: dict[str, Any],
    client: LlmClient | None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """One model call for one episode's QA texts. Returns the stage artefact.

    The record is NOT modified here -- :func:`inject` does that -- so a translation can
    be inspected, and rejected, before it touches the deliverable.
    """
    episode_idx = record.get("episode_idx")
    items = _pending(record, force=force)
    stage: dict[str, Any] = {
        "schema": "anno0829_translation_v2",
        "dataset": record.get("dataset"),
        "episode_idx": episode_idx,
        "provider": client.provider if client else None,
        "model": client.model if client else None,
        "requested": len(items),
        "items": [],
        "gpt_stage_ran": False,
    }
    if client is None or not items:
        stage["skip_reason"] = "no_client" if client is None else "nothing_pending"
        return stage

    pairs = record.get("qa_pairs") or []
    episode_glossary = _episode_glossary(record, glossary)
    lines = [
        "GLOSSARY (use these Chinese names exactly):",
        *(f"  {en} = {zh}" for en, zh in sorted(episode_glossary.items())),
        "",
        f"ORIGINAL TASK (context only, do not translate): "
        f"{record.get('original_instruction')!r}",
        "",
        "TRANSLATE these into Simplified Chinese:",
    ]
    for number, (index, field, english) in enumerate(items, start=1):
        pair_type = pairs[index].get("qa_type") or pairs[index].get("category")
        lines.append(f"  [{number}] ({field.upper()}, {pair_type}) {english}")
    lines += [
        "",
        'Reply {"items": [{"id": <number>, "zh": "<中文>"}]} with one entry per item.',
    ]

    answer = client.complete_json(
        system=TRANSLATE_SYSTEM, content=[LlmClient.text_part("\n".join(lines))]
    )
    by_id = {
        int(item["id"]): str(item.get("zh") or "")
        for item in (answer.get("items") or [])
        if isinstance(item, dict) and str(item.get("id", "")).strip().isdigit()
    }

    stage["gpt_stage_ran"] = True
    stage["model_answer"] = answer
    stage["items"] = []
    for number, (index, field, english) in enumerate(items, start=1):
        chinese = _restore_frame_prefix(english, by_id.get(number) or "")
        stage["items"].append({
            "id": number,
            "pair_index": index,
            "qa_type": pairs[index].get("qa_type") or pairs[index].get("category"),
            "field": field,
            "en": english,
            "zh": chinese or None,
            "errors": compare(english, chinese),
        })
    stage["translated"] = sum(
        1 for item in stage["items"] if item["zh"] and not item["errors"]
    )
    stage["missing"] = [
        item["id"] for item in stage["items"]
        if not item["zh"] or item["errors"]
    ]
    return stage


def inject(record: dict[str, Any], stage: dict[str, Any]) -> int:
    """Write the Chinese into the instruction record. Returns how many landed.

    Additive on purpose: an existing Chinese string is never blanked by a translation
    that came back empty. The instruction record is a paid artefact and a failed free
    stage must not be able to degrade it -- the same rule ``write_stage_json`` enforces
    one level up.
    """
    pairs = record.get("qa_pairs") or []
    written = 0
    for item in stage.get("items") or []:
        chinese = item.get("zh")
        index = item.get("pair_index")
        if (
            not chinese
            or item.get("errors")
            or not isinstance(index, int)
            or index >= len(pairs)
        ):
            continue
        field = str(item.get("field") or item.get("side") or "")
        if field.startswith("option:"):
            try:
                option_index = int(field.split(":", 1)[1])
            except ValueError:
                continue
            options_en = pairs[index].get("options_en") or []
            options_zh = pairs[index].get("options_zh")
            if not isinstance(options_zh, list) or len(options_zh) != len(options_en):
                options_zh = [None] * len(options_en)
                pairs[index]["options_zh"] = options_zh
            if option_index < 0 or option_index >= len(options_zh):
                continue
            options_zh[option_index] = chinese
        elif field in {"question", "answer", "rationale"}:
            pairs[index][f"{field}_zh"] = chinese
        else:
            continue
        written += 1

    record["translation"] = {
        "provider": stage.get("provider"),
        "model": stage.get("model"),
        "requested": stage.get("requested"),
        "written": written,
        "missing": stage.get("missing") or [],
        "glossary": "pipeline/translation/glossary.json",
    }
    return written


# --- checks -------------------------------------------------------------------
# Kept here rather than in selfcheck because they compare the two languages against
# each other, which is this module's concern; selfcheck calls them.

_HAN = re.compile(r"[㐀-鿿豈-﫿]")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_EN_HEDGE = ("about", "approximately", "roughly", "around", "~")
_ZH_HEDGE = ("约", "大约", "大概", "左右", "差不多")
_FRAME_PREFIX = re.compile(
    r"^(\[Frame\s+\d+(?:\s*->\s*Frame\s+\d+)?\])\s*",
    re.I,
)


def _restore_frame_prefix(english: str, chinese: str) -> str:
    """Keep V4 frame selectors verbatim when the translator omits them."""
    match = _FRAME_PREFIX.match(english.strip())
    if not match or _NUMBER.findall(chinese):
        return chinese
    return f"{match.group(1)} {chinese.strip()}"


def compare(english: str, chinese: str) -> list[str]:
    """Flag a Chinese rendering that says something different from its English.

    Deliberately narrow. Judging translation quality is not something a regex can do,
    so this checks only the three things that are both mechanical and load-bearing in
    this dataset: the figures, the hedge, and whether translation happened at all. A
    dropped "about" turns a hedged estimate into a measurement the metric tier does
    not support, which is precisely the claim round 2 spent its time removing.
    """
    problems: list[str] = []
    if re.fullmatch(r"[A-D]", english.strip()):
        if chinese.strip() != english.strip():
            problems.append("choice_letter_changed")
        return problems
    if not _HAN.search(chinese):
        problems.append("zh_contains_no_chinese")
    if set(_NUMBER.findall(english)) != set(_NUMBER.findall(chinese)):
        problems.append(
            f"number_mismatch:en{sorted(set(_NUMBER.findall(english)))}"
            f"!=zh{sorted(set(_NUMBER.findall(chinese)))}"
        )
    lowered = english.lower()
    if any(h in lowered for h in _EN_HEDGE) and not any(h in chinese for h in _ZH_HEDGE):
        problems.append("hedge_lost_in_translation")
    return problems


def load_glossary(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {"entries": {}}
