"""Command-line tools for rendering prompts, generating annotations, and validating saved results."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from . import config, episode as episode_mod, generate, prompts, scene as scene_mod
from . import translate as translate_mod
from . import validate
from .llm import LlmClient


def _episode_list(args) -> list[int]:
    available = config.episode_ids()
    if not available:
        details = "\n".join(f"- {item}" for item in config.input_errors())
        suffix = f"\n{details}" if details else ""
        raise SystemExit(
            "no usable episodes: the annotation/mask intersection is empty" + suffix
        )
    if args.episodes:
        wanted = [
            int(part)
            for part in args.episodes.replace(" ", "").split(",")
            if part
        ]
        missing = [idx for idx in wanted if idx not in available]
        if missing:
            raise SystemExit(
                "episodes are not in the successful annotation+mask set: "
                f"{missing}"
            )
        selected = wanted
    else:
        selected = available[: args.limit] if args.limit else available
    errors = config.input_errors(selected)
    if errors:
        raise SystemExit("input preflight failed:\n- " + "\n- ".join(errors))
    return selected


def _pairs_per_category(spec: str) -> dict[str, int]:
    """``1.a=3,1.b=3,1.c=3`` -> dict. Defaults to 3 everywhere."""
    counts = {"1.a": 3, "1.b": 3, "1.c": 3}
    for part in (spec or "").replace(" ", "").split(","):
        if not part:
            continue
        letter, _, value = part.partition("=")
        if letter not in counts:
            raise SystemExit(f"unknown category {letter!r} in --pairs")
        counts[letter] = int(value)
    return counts


def cmd_run(args) -> int:
    if args.profile == "spatial-qa-v4":
        # Lazy import keeps the established V3 command path byte-for-byte in use
        # unless the new profile is explicitly selected.
        from . import v4_run

        return v4_run.cmd_run(args)
    if getattr(args, "episodes_file", None):
        raise SystemExit("--episodes-file is supported only by --profile spatial-qa-v4")
    if getattr(args, "input_config", None):
        raise SystemExit("--config is supported only by --profile spatial-qa-v4")
    episodes = _episode_list(args)
    layout = config.resolve_run(args.run_tag).ensure()
    counts = _pairs_per_category(args.pairs)
    only = [c.strip() for c in args.categories.split(",")] if args.categories else None

    client = None
    if not args.dry_run:
        client = LlmClient(
            provider=args.provider,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
        )

    call_mode = "combined" if args.combine_categories else "per_category"
    print(f"run_tag={layout.run_tag}  episodes={episodes}  pairs={counts}  "
          f"workers={args.workers}  call_mode={call_mode}  dry_run={args.dry_run}")
    started = time.time()
    records = generate.run(
        episodes, layout,
        client=client,
        pairs_per_category=counts,
        workers=args.workers,
        with_distances=not args.no_distances,
        only_categories=only,
        combine_categories=args.combine_categories,
    )
    elapsed = time.time() - started

    meta = {
        "argv": sys.argv,
        "run_tag": layout.run_tag,
        "episodes": episodes,
        "pairs_per_category": counts,
        "call_mode": call_mode,
        "with_distances": not args.no_distances,
        "prompt_file": str(config.PROMPT_FILE),
        "annotation_dir": str(config.ANNOTATION_DIR),
        "mask_dir": str(config.MASK_DIR),
        "rgb_video_dir": str(config.RGB_VIDEO_DIR),
        "rgb_camera": config.RGB_CAMERA,
        "prompt_sha256": prompts.prompt_sha256(),
        "usage": client.usage() if client else None,
        "elapsed_s": round(elapsed, 1),
    }
    (layout.root / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_report(layout, records)
    config.update_latest_link(layout)

    if client and not args.no_translate:
        print("\ntranslating ...")
        cmd_translate(argparse.Namespace(run_tag=layout.run_tag, force=False))
        # Translation re-reads every record from disk and writes it back with the
        # Chinese added, so the report built above describes a state that no longer
        # exists on disk. Rebuild it from what is actually there. (This is also why
        # you should not run `validate` against a run while it is still translating:
        # the two stages would each write back the record they loaded.)
        write_report(layout, _load_records(layout))

    print(f"\ndone in {elapsed:.0f}s -> {layout.root}")
    return 0


def cmd_render_prompt(args) -> int:
    category = args.category
    if category not in prompts.CATEGORIES:
        raise SystemExit(f"--category must be one of {list(prompts.CATEGORIES)}")
    print(prompts.render_system(category))
    if args.episode is not None:
        errors = config.input_errors([args.episode])
        if errors:
            raise SystemExit("input preflight failed:\n- " + "\n- ".join(errors))
        ep = episode_mod.load_episode(args.episode)
        masks = episode_mod.load_mask_cache(ep)
        try:
            sc = scene_mod.build_scene(ep, masks)
        finally:
            masks.close()
        letter = prompts.LETTER[category]
        slot_ids = [f"{letter}#{i}" for i in range(1, args.pairs + 1)]
        print("\n" + "=" * 78 + "\nUSER MESSAGE\n" + "=" * 78)
        print(prompts.render_user(ep, sc, category, slot_ids,
                                  with_distances=not args.no_distances))
        print("\n" + "=" * 78)
        print(f"applicable categories for ep{args.episode}: "
              f"{prompts.applicable_categories(sc)}")
    return 0


def cmd_doctor(args) -> int:
    """Check the production Bridge roots without making an API request."""
    annotations = config.annotation_episode_ids()
    masks = config.mask_episode_ids()
    usable = sorted(annotations & masks)
    sample = usable[: max(0, args.samples)]
    errors = config.input_errors(sample)
    report = {
        "annotation_dir": str(config.ANNOTATION_DIR),
        "mask_dir": str(config.MASK_DIR),
        "lerobot_dataset_dir": str(config.LEROBOT_DATASET_DIR),
        "rgb_video_dir": str(config.RGB_VIDEO_DIR),
        "rgb_camera": config.RGB_CAMERA,
        "prompt_file": str(config.PROMPT_FILE),
        "output_root": str(config.OUTPUT_ROOT),
        "annotation_records": len(annotations),
        "mask_records": len(masks),
        "usable_episodes": len(usable),
        "rejected_without_masks": len(annotations - masks),
        "sample_episodes_checked": sample,
        "sample_video_paths": [str(config.rgb_video_path(idx)) for idx in sample],
        "errors": errors,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if errors or not usable else 0


def _load_records(layout: config.Layout) -> list[dict[str, Any]]:
    paths = sorted(layout.instructions.glob("episode_*_spatial.json"))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def cmd_validate(args) -> int:
    """Re-run the structural checks over artefacts on disk. Zero API calls.

    Re-classifies every pair from scratch: a pair previously rejected can come back
    into ``qa_pairs`` if you relaxed a rule, and vice versa. That is the point -- it
    is how you iterate on validate.py without paying for another run.
    """
    layout = config.resolve_run(args.run_tag)
    meta_path = layout.root / "run_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if str(meta.get("profile") or "").startswith("spatial-qa-v4"):
            from . import v4_run

            return v4_run.cmd_validate(args)
    records = _load_records(layout)
    for record in records:
        everything = (
            (record.get("qa_pairs") or [])
            + (record.get("rejected_pairs") or [])
            + (record.get("refused_pairs") or [])
        )
        ctx = {
            "slot_ids": [p["slot_id"] for p in everything],
            "original_instruction": record.get("original_instruction"),
        }
        findings = validate.check_episode(everything, ctx)
        kept, rejected, refused = [], [], []
        for pair in everything:
            pair_findings = [f._asdict() for f in findings.get(pair["slot_id"], [])]
            pair["findings"] = pair_findings
            if pair.get("refused_reason"):
                refused.append(pair)
            elif any(f["severity"] == validate.ERROR for f in pair_findings):
                rejected.append(pair)
            else:
                kept.append(pair)
        record["qa_pairs"], record["rejected_pairs"], record["refused_pairs"] = (
            kept, rejected, refused
        )
        path = layout.instructions / f"episode_{record['episode_idx']:06d}_spatial.json"
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    generate.write_index(records, layout)
    write_report(layout, records)
    print(f"revalidated {len(records)} episodes -> {layout.reports}")
    return 0


def cmd_translate(args) -> int:
    layout = config.resolve_run(args.run_tag)
    meta_path = layout.root / "run_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if str(meta.get("profile") or "").startswith("spatial-qa-v4"):
            from . import v4_run

            return v4_run.cmd_translate(args)
    layout.translation.mkdir(parents=True, exist_ok=True)
    records = _load_records(layout)
    client = LlmClient(
        provider=config.TRANSLATE_PROVIDER,
        model=config.TRANSLATE_MODEL,
        reasoning_effort=config.TRANSLATE_REASONING_EFFORT,
    )
    glossary_path = layout.translation / "glossary.json"
    existing = translate_mod.load_glossary(glossary_path)
    glossary = translate_mod.build_glossary(
        records, client, existing=existing, force=args.force
    )
    glossary_path.write_text(
        json.dumps(glossary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    written = 0
    for record in records:
        stage = translate_mod.translate_record(
            record, glossary, client, force=args.force
        )
        (layout.translation / f"episode_{record['episode_idx']:06d}_translation.json"
         ).write_text(json.dumps(stage, indent=2, ensure_ascii=False), encoding="utf-8")
        written += translate_mod.inject(record, stage)
        path = layout.instructions / f"episode_{record['episode_idx']:06d}_spatial.json"
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"translated {written} texts across {len(records)} episodes")
    return 0


def write_report(layout: config.Layout, records: list[dict[str, Any]]) -> None:
    layout.reports.mkdir(parents=True, exist_ok=True)
    codes: dict[str, int] = {}
    modes: dict[str, int] = {}
    by_category: dict[str, dict[str, int]] = {}
    detail = []
    for record in records:
        for bucket in ("qa_pairs", "rejected_pairs", "refused_pairs"):
            for pair in record.get(bucket) or []:
                letter = pair.get("qa_type") or "?"
                slot = by_category.setdefault(
                    letter, {"kept": 0, "rejected": 0, "refused": 0}
                )
                slot[bucket.split("_")[0] if bucket != "qa_pairs" else "kept"] += 1
                if bucket == "qa_pairs":
                    modes[pair.get("reference_mode") or "?"] = (
                        modes.get(pair.get("reference_mode") or "?", 0) + 1
                    )
                for finding in pair.get("findings") or []:
                    codes[finding["code"]] = codes.get(finding["code"], 0) + 1
                    detail.append(
                        {
                            "episode_idx": record["episode_idx"],
                            "slot_id": pair.get("slot_id"),
                            **finding,
                        }
                    )
    (layout.reports / "validation.json").write_text(
        json.dumps({"findings": detail, "counts": codes}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [f"# {layout.run_tag}", "", "## pairs by category", "",
             "| category | kept | rejected | refused |", "|---|---|---|---|"]
    for letter in sorted(by_category):
        row = by_category[letter]
        lines.append(
            f"| {letter} | {row['kept']} | {row['rejected']} | {row['refused']} |"
        )
    lines += ["", "## reference_mode (kept pairs)", ""]
    total = sum(modes.values()) or 1
    for mode, count in sorted(modes.items(), key=lambda kv: -kv[1]):
        lines.append(f"- {mode}: {count} ({100 * count / total:.0f}%)")
    lines += ["", "## validation findings", ""]
    if codes:
        for code, count in sorted(codes.items(), key=lambda kv: -kv[1]):
            lines.append(f"- {code}: {count}")
    else:
        lines.append("- none")
    lines += ["", "## segmentation, as the model read it", ""]
    n_faults = sum(len(_fault_rows(r)) for r in records)
    n_observed = sum(len(r.get("unnumbered_objects") or []) for r in records)
    n_used = sum(
        1
        for r in records
        for p in (r.get("qa_pairs") or [])
        if p.get("uses_unnumbered")
    )
    eps_with = sum(1 for r in records if r.get("unnumbered_objects"))
    lines += [
        f"- faults reported: {n_faults}",
        f"- objects the list never numbered: {n_observed}, on {eps_with} episodes",
        f"- delivered pairs resting on one of those: {n_used}",
    ]
    lines += [
        "",
        "Coverage is structural only. Landmark uniqueness, the disambiguation "
        "strike-out test, `descriptive`-on-the-target and instruction preservation "
        "are not checkable without a model; see the validate.py docstring.",
        "",
    ]
    (layout.reports / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    write_index_md(layout, records)


CATEGORY_ZH = {
    "1.a": "简单物体空间关系",
    "1.b": "比较物体关系",
    "1.c": "空间计数",
}
MODE_ZH = {
    "disambiguating": "消歧指代",
    "descriptive": "描述性指代",
    "locating": "位置建立",
    "region": "台面区域指代",
}


def _fault_rows(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The episode's segmentation faults, whichever schema wrote the record.

    Records from before 2026-09-04 carry ``segmentation_faults`` as ``{letter: text}``
    -- one free-text sentence per call. Reading those with ``.get("numbers")`` would
    not raise, it would print ``None — None`` for every fault, so the older shape is
    converted rather than tolerated. ``report`` and ``validate`` both run over runs on
    disk, so this path is exercised whenever an old run is re-reported.
    """
    faults = record.get("segmentation_faults")
    if isinstance(faults, list):
        return [f for f in faults if isinstance(f, dict)]
    if isinstance(faults, dict):
        return [
            {"numbers": [], "kind": None, "detail": text, "reported_by": [letter]}
            for letter, text in sorted(faults.items())
            if text
        ]
    return []


def write_index_md(layout: config.Layout, records: list[dict[str, Any]]) -> None:
    """The reviewable document: every pair beside the pictures it was written from.

    Ordered for a reader, not for a machine. The model's own ``disambiguation`` note
    is printed under each pair because it is the one claim a reviewer can check
    directly against the photograph -- "what did the spatial phrase rule out" is the
    whole question this dataset asks, and a pair whose note does not survive a look at
    the picture is wrong however well it reads.

    Refusals and the segmentation faults the model reported get their own sections
    rather than being dropped. On a scene with two objects, refusing is the correct
    outcome, and a run that showed only its successes would hide that.
    """
    kept = sum(len(r.get("qa_pairs") or []) for r in records)
    refused = sum(len(r.get("refused_pairs") or []) for r in records)
    rejected = sum(len(r.get("rejected_pairs") or []) for r in records)
    translated = sum(
        1 for r in records for p in (r.get("qa_pairs") or [])
        if p.get("question_zh") and p.get("answer_zh")
    )

    out = [
        f"# Spatial instruction QA — {layout.run_tag}",
        "",
        f"{len(records)} episodes, {kept} QA pairs produced, {translated} translated "
        f"into Chinese, {refused} refused, {rejected} rejected by validation.",
        "",
        "The model chooses the referent itself. The object list and the scene graph are "
        "given to it as a *prior, not a verdict* — so the pairs below are evidence of "
        "the model's own spatial judgement, not of a descriptor table it was handed.",
        "",
        "Every pair declares a **reference mode**. `why` is the model's own statement of "
        "what the spatial phrase ruled out; it is the line to check against the "
        "photograph, because a pair can read perfectly and still rest on a relation the "
        "picture does not support.",
        "",
        "**English is the annotated text**; the Chinese below it is a later translation "
        "pass and is shown second so a reviewer reads the source, not the derivative.",
        "",
    ]

    for record in sorted(records, key=lambda r: r["episode_idx"]):
        idx = record["episode_idx"]
        scene = record.get("scene") or {}
        out.append(f"## episode {idx}")
        out.append("")
        out.append(f"- original: `{record.get('original_instruction')}`")
        cats = ", ".join(
            prompts.LETTER.get(c, c) for c in (record.get("categories_run") or [])
        )
        out.append(f"- action: `{record.get('action_class') or 'unknown'}` · "
                   f"categories run: {cats}")
        duplicates = set(scene.get("duplicate_tags") or [])
        objects = "，".join(
            f"({i['tag']}) {i['label']}"
            + ("〔同类多个〕" if i["tag"] in duplicates else "")
            + ("〔BEFORE 不可见〕" if not i.get("visible_at_reference", True) else "")
            for i in scene.get("instances") or []
        )
        out.append(f"- objects: {objects}")
        for group in scene.get("same_kind_groups") or []:
            flag = "" if group.get("reliable") else (
                "  ⚑ " + ",".join(group.get("unreliable_reasons") or [])
            )
            out.append(
                f"- same-kind group: `{group['kind']}` ×{group['count']}{flag}"
            )
        out.append("")
        ref, end = scene.get("reference_frame"), scene.get("end_frame")
        out += [
            f"| BEFORE (frame {ref}) | AFTER (frame {end}) |",
            "| --- | --- |",
            f'| <img src="../visual/episode_{idx:06d}/numbered_start.png" width="380"> '
            f'| <img src="../visual/episode_{idx:06d}/numbered_end.png" width="380"> |',
            "",
        ]

        for pair in record.get("qa_pairs") or []:
            letter = pair.get("qa_type") or "?"
            mode = pair.get("reference_mode") or "?"
            warns = [f["code"] for f in pair.get("findings") or []]
            flag = f"  ⚑ `{'`, `'.join(warns)}`" if warns else ""
            out.append(
                f"- **{CATEGORY_ZH.get(letter, letter)}** `{pair['slot_id']}` · "
                f"{MODE_ZH.get(mode, mode)} ({mode}){flag}"
            )
            out.append(f"  - **Q** {pair.get('question_en')}")
            out.append(f"  - **A** {pair.get('answer_en')}")
            if pair.get("question_zh"):
                out.append(f"  - *Q* {pair['question_zh']}")
            if pair.get("answer_zh"):
                out.append(f"  - *A* {pair['answer_zh']}")
            if pair.get("disambiguation"):
                out.append(f"  - why: {pair['disambiguation']}")

        rejected_pairs = record.get("rejected_pairs") or []
        if rejected_pairs:
            out += ["", "**校验不通过（已从交付集移出）**", ""]
            for pair in rejected_pairs:
                codes = ", ".join(
                    f"`{f['code']}`" for f in pair.get("findings") or []
                    if f["severity"] == "error"
                )
                out.append(f"- `{pair['slot_id']}` {codes}")
                out.append(f"  - **A** {pair.get('answer_en')}")

        refused_pairs = record.get("refused_pairs") or []
        if refused_pairs:
            out += ["", "**模型拒绝产出**（场景不支持时这是正确结果）", ""]
            for pair in refused_pairs:
                out.append(f"- `{pair['slot_id']}` — {pair.get('refused_reason')}")

        faults = _fault_rows(record)
        if faults:
            out += ["", "**模型报告的分割问题**（针对上游重做分割）", ""]
            for fault in faults:
                numbers = ", ".join(f"({n})" for n in fault.get("numbers") or [])
                seen = ",".join(fault.get("reported_by") or [])
                kind = f"`{fault['kind']}`" if fault.get("kind") else ""
                head = " ".join(x for x in (numbers, kind) if x) or "—"
                out.append(f"- {head} — {fault.get('detail')}  〔{seen}〕")

        observed = record.get("unnumbered_objects") or []
        if observed:
            out += ["", "**模型看到但清单未编号的物体**（可被 QA 使用）", ""]
            for item in observed:
                mark = "" if item.get("confidence") == "sure" else "  ⚑ unsure"
                out.append(
                    f"- `{item.get('ref')}` {item.get('label')} — "
                    f"{item.get('where')}{mark}"
                )
            used = sorted({
                ref
                for pair in (record.get("qa_pairs") or [])
                for ref in (pair.get("uses_unnumbered") or [])
            })
            if used:
                out.append(f"- 被交付 QA 使用: {', '.join(f'`{r}`' for r in used)}")

        missing = record.get("missing_slot_ids") or []
        if missing:
            out += ["", f"**模型未回填的 id**: {', '.join(missing)}"]
        out.append("")

    (layout.instructions / "index.md").write_text("\n".join(out), encoding="utf-8")


def cmd_report(args) -> int:
    layout = config.resolve_run(args.run_tag)
    write_report(layout, _load_records(layout))
    print((layout.reports / "summary.md").read_text(encoding="utf-8"))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="annotate episodes")
    run.add_argument(
        "--profile",
        choices=("spatial-instruction-v3", "spatial-qa-v4"),
        default="spatial-instruction-v3",
        help="V3 is unchanged; V4 adds operation and scene QA plus optional Chinese",
    )
    episode_source = run.add_mutually_exclusive_group()
    episode_source.add_argument(
        "--episodes",
        help="comma-separated indices; V4 accepts bridge:1,fractal:21230,droid:0",
    )
    episode_source.add_argument(
        "--episodes-file",
        help=(
            "V4 batch input: UTF-8 file containing comma/whitespace-separated "
            "bridge:ID, fractal:ID or droid:ID refs; # comments are allowed"
        ),
    )
    run.add_argument("--limit", type=int, help="first N episodes on disk")
    run.add_argument(
        "--config", dest="input_config",
        help="V4 dataset YAML: separate LeRobot/scene-graph roots; Droid also requires source_episode_map",
    )
    run.add_argument("--run-tag", default="0904-output-v1")
    run.add_argument("--pairs", default="1.a=3,1.b=3,1.c=3")
    run.add_argument("--categories", help="restrict to e.g. 1.a,1.b")
    run.add_argument("--workers", type=int, default=5)
    run.add_argument(
        "--combine-categories",
        action="store_true",
        help="request all selected category slots in one model call per episode",
    )
    run.add_argument("--provider", default=None)
    run.add_argument("--model", default=None)
    run.add_argument("--reasoning-effort", default=None)
    run.add_argument("--max-completion-tokens", type=int, default=None)
    run.add_argument("--no-distances", action="store_true",
                     help="withhold the 1.b distance table")
    run.add_argument("--no-translate", action="store_true")
    run.add_argument(
        "--no-resume",
        action="store_true",
        help=(
            "V4: re-annotate every requested episode even if this run_tag already "
            "holds a finished record for it; the default reuses those and pays only "
            "for what is unfinished"
        ),
    )
    run.add_argument(
        "--strict-validation",
        action="store_true",
        help=(
            "V4 diagnostic only: run local semantic rules and hard-reject their "
            "errors; default audit-only mode skips those rules"
        ),
    )
    run.add_argument("--dry-run", action="store_true",
                     help="render and write both messages, make no API call")
    run.set_defaults(func=cmd_run)

    doctor = sub.add_parser("doctor", help="check production input paths; no API call")
    doctor.add_argument("--samples", type=int, default=3)
    doctor.set_defaults(func=cmd_doctor)

    render = sub.add_parser("render-prompt", help="print what the model would be sent")
    render.add_argument("--category", default="1.a_relation_simple")
    render.add_argument("--episode", type=int, default=None)
    render.add_argument("--pairs", type=int, default=3)
    render.add_argument("--no-distances", action="store_true")
    render.set_defaults(func=cmd_render_prompt)

    val = sub.add_parser(
        "validate", help="reconcile stored replies; optional strict diagnostics"
    )
    val.add_argument("--run-tag", default="latest")
    val.add_argument(
        "--strict-validation",
        action="store_true",
        help=(
            "V4 diagnostic only: run local semantic rules with hard rejection; "
            "default only repeats audit-only slot reconciliation"
        ),
    )
    val.set_defaults(func=cmd_validate)

    tr = sub.add_parser("translate", help="add Chinese to a finished run")
    tr.add_argument("--run-tag", default="latest")
    tr.add_argument("--force", action="store_true")
    tr.set_defaults(func=cmd_translate)

    rep = sub.add_parser("report", help="rebuild reports/ from instructions/")
    rep.add_argument("--run-tag", default="latest")
    rep.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
