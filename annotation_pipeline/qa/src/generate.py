"""One episode in, one annotation record out.

The shape of a run: for each episode, build the scene and the three images once, then
either make one call per applicable category (the historical default) or one combined
call for every requested category.  Combined mode emits the shared rulebook once,
keeps each category's guidance/rules/examples in a labelled section, uploads the three
images once, and asks for every category slot in one JSON reply.

Parallelism is over episodes, not categories, and ``LlmClient`` takes a lock around
its usage counters.
"""

from __future__ import annotations

import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from . import config, episode as episode_mod, prompts, scene as scene_mod, validate, visual
from .llm import LlmClient

MODEL_INPUT_IMAGES = ("clean_reference.jpg", "numbered_start.png", "numbered_end.png")

SCHEMA_VERSION = "spatial_instruction_annotation_v3"


def reconcile(
    reply: dict[str, Any], slot_ids: list[str], letter: str
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Match the model's ``pairs[]`` back to the ids we asked for.

    Strict and total on purpose. An id we did not ask for is dropped rather than
    accepted, and an id we asked for and did not get back is *recorded* rather than
    silently absent -- a short reply and a refusal look identical in the output
    otherwise, and only one of them is a problem.
    """
    return reconcile_slots(reply, [(slot_id, letter) for slot_id in slot_ids])


def reconcile_slots(
    reply: dict[str, Any], requested: list[tuple[str, str]]
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Reconcile one reply that may contain slots from several categories."""
    slot_ids = [slot_id for slot_id, _ in requested]
    letters = dict(requested)
    by_id: dict[str, dict[str, Any]] = {}
    unknown: list[str] = []
    for item in reply.get("pairs") or []:
        slot_id = str(item.get("slot_id") or "")
        if slot_id in slot_ids and slot_id not in by_id:
            by_id[slot_id] = item
        else:
            unknown.append(slot_id or "<missing slot_id>")

    pairs: list[dict[str, Any]] = []
    for slot_id in slot_ids:
        item = by_id.get(slot_id)
        if item is None:
            continue
        letter = letters[slot_id]
        pairs.append(
            {
                "slot_id": slot_id,
                # The prompt we sent is the ground truth for the category, not what
                # the model echoed back in `qa_type`.
                "qa_type": letter,
                "question_en": (item.get("question") or None),
                "answer_en": (item.get("answer") or None),
                "question_zh": None,
                "answer_zh": None,
                "reference_mode": item.get("reference_mode"),
                "disambiguation": item.get("disambiguation"),
                # Which objects this pair leans on that the segmentation never
                # numbered. Carried per pair rather than per episode because it is a
                # property of the sentence: a delivery that wants only fully-segmented
                # ground truth filters on this field, and everything else is unaffected.
                "uses_unnumbered": _ref_list(item.get("uses_unnumbered")),
                "refused_reason": item.get("refused_reason") or None,
                "model_qa_type": item.get("qa_type"),
            }
        )
    missing = [s for s in slot_ids if s not in by_id]
    return pairs, missing, unknown


def _ref_list(value: Any) -> list[str]:
    """A model-supplied list of `unnumbered_objects` refs, defensively."""
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    return []


def _fault_list(reply: dict[str, Any]) -> list[dict[str, Any]]:
    """The reply's `faults`, tolerating the free-text form the old schema used.

    Runs made before 2026-09-04 returned ``segmentation_faults`` as one sentence. Both
    shapes end up as a list of dicts here so the report and any downstream consumer
    have one thing to read.
    """
    faults = reply.get("faults")
    if isinstance(faults, list):
        return [f for f in faults if isinstance(f, dict)]
    legacy = reply.get("segmentation_faults")
    if isinstance(legacy, str) and legacy.strip():
        return [{"numbers": [], "kind": "unspecified", "detail": legacy.strip()}]
    if isinstance(legacy, list):
        return [f for f in legacy if isinstance(f, dict)]
    return []


def _merge_reply_details(
    reply: dict[str, Any],
    reporter: str,
    faults: list[dict[str, Any]],
    unnumbered: list[dict[str, Any]],
) -> None:
    """Merge global diagnostics from one provider reply into episode output."""
    for fault in _fault_list(reply):
        key = (
            tuple(sorted(str(number) for number in fault.get("numbers") or [])),
            str(fault.get("kind") or ""),
        )
        for seen in faults:
            if seen["_key"] == key:
                if reporter not in seen["reported_by"]:
                    seen["reported_by"].append(reporter)
                break
        else:
            faults.append({
                "_key": key,
                "numbers": fault.get("numbers") or [],
                "kind": fault.get("kind"),
                "detail": fault.get("detail"),
                "reported_by": [reporter],
            })

    for observed in reply.get("unnumbered_objects") or []:
        if not isinstance(observed, dict):
            continue
        ref = str(observed.get("ref") or "")
        for seen in unnumbered:
            if seen["ref"] == ref and seen["label"] == observed.get("label"):
                if reporter not in seen["reported_by"]:
                    seen["reported_by"].append(reporter)
                break
        else:
            unnumbered.append({
                "ref": ref,
                "label": observed.get("label"),
                "where": observed.get("where"),
                "confidence": observed.get("confidence"),
                "reported_by": [reporter],
            })


def annotate_episode(
    episode_idx: int,
    client: LlmClient | None,
    layout: config.Layout,
    *,
    pairs_per_category: dict[str, int],
    with_distances: bool = True,
    only_categories: list[str] | None = None,
    combine_categories: bool = False,
) -> dict[str, Any]:
    """Build the inputs, make the calls, assemble the record.

    ``client is None`` is the dry run: everything except the calls, with both rendered
    messages written to ``pipeline/calls/*.request.json``.
    """
    started = time.time()
    ep = episode_mod.load_episode(episode_idx)
    masks = episode_mod.load_mask_cache(ep)
    try:
        sc = scene_mod.build_scene(ep, masks)
        rgb = episode_mod.rgb_frames(episode_idx)
        visual_dir = layout.visual / f"episode_{episode_idx:06d}"
        manifest = visual.build_package(ep, masks, sc.numbering, sc.frames, rgb, visual_dir)
        (visual_dir / "visual_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    finally:
        masks.close()

    categories = prompts.applicable_categories(sc)
    if only_categories:
        categories = [c for c in categories if prompts.LETTER[c] in only_categories]

    image_parts = [
        LlmClient.image_part(visual_dir / name) for name in MODEL_INPUT_IMAGES
    ]

    qa_pairs: list[dict[str, Any]] = []
    missing_slot_ids: list[str] = []
    unknown_slot_ids: list[str] = []
    faults: list[dict[str, Any]] = []
    unnumbered: list[dict[str, Any]] = []
    notes: dict[str, Any] = {}

    requested_by_category: list[tuple[str, str, list[str]]] = []
    for category in categories:
        letter = prompts.LETTER[category]
        count = pairs_per_category.get(letter, 3)
        requested_by_category.append(
            (category, letter, [f"{letter}#{i}" for i in range(1, count + 1)])
        )

    if combine_categories:
        requested = [
            (slot_id, letter)
            for _, letter, slot_ids in requested_by_category
            for slot_id in slot_ids
        ]
        slot_ids = [slot_id for slot_id, _ in requested]
        system = prompts.render_system_combined(categories)
        user = prompts.render_user_combined(
            ep, sc, categories, slot_ids, with_distances=with_distances
        )
        artefact: dict[str, Any] = {
            "episode_idx": episode_idx,
            "call_mode": "combined",
            "categories": categories,
            "slot_ids": slot_ids,
            "system": system,
            "user": user,
        }
        call_path = layout.calls / f"episode_{episode_idx:06d}_combined.json"
        request_path = call_path.with_suffix(".request.json")
        request_path.write_text(
            json.dumps(artefact, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        if client is not None:
            call_label = "+".join(letter for _, letter, _ in requested_by_category)
            call_started = time.time()
            print(
                f"    ep{episode_idx:>6} {call_label} calling {client.model} ...",
                flush=True,
            )
            try:
                reply = client.complete_json(
                    system=system, content=[*image_parts, LlmClient.text_part(user)]
                )
            except Exception as exc:
                artefact["elapsed_s"] = round(time.time() - call_started, 1)
                artefact["error"] = f"{type(exc).__name__}: {exc}"
                call_path.with_suffix(".error.json").write_text(
                    json.dumps(artefact, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(
                    f"    ep{episode_idx:>6} {call_label} failed after "
                    f"{artefact['elapsed_s']:.1f}s",
                    flush=True,
                )
                raise
            artefact["elapsed_s"] = round(time.time() - call_started, 1)
            artefact["reply"] = reply
            call_path.write_text(
                json.dumps(artefact, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(
                f"    ep{episode_idx:>6} {call_label} done in "
                f"{artefact['elapsed_s']:.1f}s",
                flush=True,
            )

            got, missing, unknown = reconcile_slots(reply, requested)
            qa_pairs += got
            missing_slot_ids += missing
            unknown_slot_ids += unknown
            _merge_reply_details(reply, "combined", faults, unnumbered)
            notes["combined"] = reply.get("notes")
    else:
        for category, letter, slot_ids in requested_by_category:
            system = prompts.render_system(category)
            # Later calls see earlier pairs so the cross-category diversity rule has
            # evidence to compare against in per-category mode.
            written = [
                pair
                for pair in qa_pairs
                if pair.get("question_en") and not pair.get("refused_reason")
            ]
            user = prompts.render_user(
                ep,
                sc,
                category,
                slot_ids,
                with_distances=with_distances,
                already_written=written,
            )
            artefact = {
                "episode_idx": episode_idx,
                "call_mode": "per_category",
                "category": category,
                "slot_ids": slot_ids,
                "system": system,
                "user": user,
            }
            call_path = layout.calls / f"episode_{episode_idx:06d}_{letter}.json"
            request_path = call_path.with_suffix(".request.json")
            request_path.write_text(
                json.dumps(artefact, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            if client is None:
                continue

            call_started = time.time()
            print(
                f"    ep{episode_idx:>6} {letter} calling {client.model} ...", flush=True
            )
            try:
                reply = client.complete_json(
                    system=system, content=[*image_parts, LlmClient.text_part(user)]
                )
            except Exception as exc:
                artefact["elapsed_s"] = round(time.time() - call_started, 1)
                artefact["error"] = f"{type(exc).__name__}: {exc}"
                call_path.with_suffix(".error.json").write_text(
                    json.dumps(artefact, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(
                    f"    ep{episode_idx:>6} {letter} failed after "
                    f"{artefact['elapsed_s']:.1f}s",
                    flush=True,
                )
                raise
            artefact["elapsed_s"] = round(time.time() - call_started, 1)
            artefact["reply"] = reply
            call_path.write_text(
                json.dumps(artefact, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(
                f"    ep{episode_idx:>6} {letter} done in "
                f"{artefact['elapsed_s']:.1f}s",
                flush=True,
            )

            got, missing, unknown = reconcile(reply, slot_ids, letter)
            qa_pairs += got
            missing_slot_ids += missing
            unknown_slot_ids += unknown
            _merge_reply_details(reply, letter, faults, unnumbered)
            notes[letter] = reply.get("notes")

    for fault in faults:
        fault.pop("_key", None)

    # --- structural validation ----------------------------------------------
    ctx = {
        "slot_ids": [p["slot_id"] for p in qa_pairs] + missing_slot_ids,
        "original_instruction": ep.instruction,
    }
    findings = validate.check_episode(qa_pairs, ctx)
    kept, rejected, refused = [], [], []
    for pair in qa_pairs:
        pair_findings = [f._asdict() for f in findings.get(pair["slot_id"], [])]
        pair["findings"] = pair_findings
        if pair["refused_reason"]:
            refused.append(pair)
        elif any(f["severity"] == validate.ERROR for f in pair_findings):
            rejected.append(pair)
        else:
            kept.append(pair)

    return {
        "schema_version": SCHEMA_VERSION,
        "episode_idx": episode_idx,
        "status": "dry_run" if client is None else "ok",
        "original_instruction": ep.instruction,
        "action_class": ep.action_class,
        "categories_run": categories,
        "qa_pairs": kept,
        "rejected_pairs": rejected,
        "refused_pairs": refused,
        "missing_slot_ids": missing_slot_ids,
        "unknown_slot_ids": unknown_slot_ids,
        "segmentation_faults": faults,
        "unnumbered_objects": unnumbered,
        "model_notes": notes,
        "scene": sc.to_dict(),
        "source": {
            "annotation": str(config.annotation_path(episode_idx)),
            "masks": str(config.mask_npz_path(episode_idx)),
            "rgb_video": str(config.rgb_video_path(episode_idx)),
            "prompt_file": str(config.PROMPT_FILE),
            "prompt_sha256": prompts.prompt_sha256(),
            "provider": client.provider if client else None,
            "model": client.model if client else None,
            "reasoning_effort": client.reasoning_effort if client else None,
            "with_distances": with_distances,
            "call_mode": "combined" if combine_categories else "per_category",
        },
        "elapsed_s": round(time.time() - started, 1),
    }


def run(
    episode_ids: list[int],
    layout: config.Layout,
    *,
    client: LlmClient | None,
    pairs_per_category: dict[str, int],
    workers: int = 5,
    with_distances: bool = True,
    only_categories: list[str] | None = None,
    combine_categories: bool = False,
) -> list[dict[str, Any]]:
    """Annotate every episode, writing one record each. Failures do not stop the run."""
    layout.ensure()
    records: list[dict[str, Any]] = []

    def one(idx: int) -> dict[str, Any]:
        try:
            record = annotate_episode(
                idx, client, layout,
                pairs_per_category=pairs_per_category,
                with_distances=with_distances,
                only_categories=only_categories,
                combine_categories=combine_categories,
            )
        except Exception as exc:  # noqa: BLE001 - one bad episode must not kill the run
            record = {
                "schema_version": SCHEMA_VERSION,
                "episode_idx": idx,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=6),
                "qa_pairs": [],
            }
        path = layout.instructions / f"episode_{idx:06d}_spatial.json"
        path.write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return record

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(one, idx): idx for idx in episode_ids}
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            status = record["status"]
            n = len(record.get("qa_pairs") or [])
            print(
                f"  ep{record['episode_idx']:>6}  {status:<8} "
                f"kept={n:<2} rejected={len(record.get('rejected_pairs') or []):<2} "
                f"refused={len(record.get('refused_pairs') or []):<2} "
                f"{record.get('error', '')}",
                flush=True,
            )

    records.sort(key=lambda r: r["episode_idx"])
    write_index(records, layout)
    return records


def write_index(records: list[dict[str, Any]], layout: config.Layout) -> None:
    index = {
        "run_tag": layout.run_tag,
        "episodes": [
            {
                "episode_idx": r["episode_idx"],
                "status": r["status"],
                "instruction": r.get("original_instruction"),
                "categories_run": r.get("categories_run"),
                "kept": len(r.get("qa_pairs") or []),
                "rejected": len(r.get("rejected_pairs") or []),
                "refused": len(r.get("refused_pairs") or []),
                "missing": len(r.get("missing_slot_ids") or []),
                "faults": len(r.get("segmentation_faults") or []),
                "unnumbered": len(r.get("unnumbered_objects") or []),
            }
            for r in records
        ],
    }
    (layout.instructions / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8"
    )
