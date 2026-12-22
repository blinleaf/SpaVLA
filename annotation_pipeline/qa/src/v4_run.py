"""End-to-end runner for English-first spatial-QA V4.

One eligible episode produces one Chat Completions request containing one paired
three-timepoint storyboard, deterministic metric/transformed contracts, and bounded
open-world visual slots for 1.a/1.b/1.c. Default audit-only mode performs no semantic post-validation:
the multimodal model accepts or refuses each slot. Opt-in strict rejections, model
refusals, and unused reserves remain auditable in the episode record.
An independent text-only pass may then add Chinese delivery fields.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
import traceback
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config
from . import translate as translate_mod
from .llm import LlmClient
from .v4_prompt import model_task_order, prompt_path, prompt_sha256, render_system, render_user
from .v4_rules import RulePlan, build_rule_plan
from .v4_config import InputConfig, InputConfigError, load_input_config
from .v4_delivery import SCHEMA_VERSION as DELIVERY_SCHEMA_VERSION, delivery_path, write_delivery
from .v4_sources import EpisodeRef, load_source, parse_episode_refs, preflight, resolve_source
from .v4_validate import reconcile_and_validate
from .v4_visual import build_storyboards


SCHEMA_VERSION = "spatial_qa_annotation_v4.7"
PROFILE = "spatial-qa-v4-open-world-en"
MODEL_INPUT_IMAGES = ("paired_storyboard.jpg",)

def _model_input_options(dataset: str) -> dict[str, str]:
    """Record image presentation separately from annotation semantics."""
    if dataset in ("bridge", "droid"):
        return {"content_order": "text_then_image", "image_detail": "high"}
    return {"content_order": "image_then_text", "image_detail": "auto_default"}


def _model_content(dataset: str, user: str, image_paths: Iterable[Path]) -> list[dict[str, Any]]:
    """Use the original mosaic without crops, relabeling, or visual hints.

    Bridge and Droid place explicit high-detail evidence after the numeric priors.
    Fractal retains its previous ordering and default image detail.
    """
    options = _model_input_options(dataset)
    images = [LlmClient.image_part(Path(path)) for path in image_paths]
    if options["image_detail"] == "high":
        for image in images:
            image["image_url"]["detail"] = "high"
    text = LlmClient.text_part(user)
    return [text, *images] if options["content_order"] == "text_then_image" else [*images, text]


FAMILY_ZH = {
    "spatial_operation_instruction": "2.1 空间操作指令",
    "spatial_relation_qa": "2.2 空间关系 QA",
}

CATEGORY_ZH = {
    "spatial_relative_reference": "空间相对指代",
    "spatial_distance_reference": "空间距离指代",
    "spatial_relative_relation": "空间相对关系",
    "spatial_distance": "空间距离",
    "complex_spatial_reasoning": "复杂空间推理",
    "operation_state": "操作状态",
}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(path)


def _episode_paths(layout: config.Layout, ref: EpisodeRef) -> dict[str, Path]:
    name = f"episode_{ref.episode_idx:06d}"
    return {
        "instruction": layout.instructions / ref.dataset / f"{name}_spatial_qa_v4.json",
        "visual": layout.visual / ref.dataset / name,
        "call": layout.calls / ref.dataset / f"{name}_spatial_qa_v4.json",
        "request": layout.calls / ref.dataset / f"{name}_spatial_qa_v4.request.json",
        "error": layout.calls / ref.dataset / f"{name}_spatial_qa_v4.error.json",
        "plan": layout.pipeline / "plans" / ref.dataset / f"{name}_rule_plan.json",
    }


def _base_record(ref: EpisodeRef, plan: RulePlan, source: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": PROFILE,
        "dataset": ref.dataset,
        "episode_idx": ref.episode_idx,
        "episode_key": ref.key,
        "frame_indexing": "zero_based",
        "original_instruction": plan.context.get("original_instruction"),
        "action_class": plan.context.get("action_class"),
        "source": source,
        "eligibility": plan.eligibility,
        "keyframes": plan.keyframes,
        "quota_status": plan.quotas,
        "planning_refusals": plan.planning_refusals,
        "object_inventory_complete": None,
        "action_target_audit": None,
        "faults": [],
        "unnumbered_objects": [],
        "audit_findings": [],
        "qa_pairs": [],
        "reserve_pairs": [],
        "rejected_pairs": [],
        "refused_pairs": [],
        "missing_slot_ids": [],
        "unknown_slot_ids": [],
        "duplicate_slot_ids": [],
        "model_call": None,
        "timing": {},
    }


def _write_episode_record(layout: config.Layout, record: dict[str, Any]) -> None:
    ref = EpisodeRef(record["dataset"], int(record["episode_idx"]))
    _write_json(_episode_paths(layout, ref)["instruction"], record)
    write_delivery(layout.root, record)


def _annotate_one(
    ref: EpisodeRef,
    layout: config.Layout,
    *,
    client: LlmClient | None,
    system: str,
    max_completion_tokens: int | None,
    strict_validation: bool = False,
    inputs: InputConfig | None = None,
) -> dict[str, Any]:
    paths_out = _episode_paths(layout, ref)
    started = time.perf_counter()
    phase: dict[str, float] = {}
    source_paths = None
    plan: RulePlan | None = None
    try:
        phase_started = time.perf_counter()
        source_paths = resolve_source(ref, inputs)
        episode, masks, source_paths = load_source(ref, inputs)
        phase["load_source_s"] = round(time.perf_counter() - phase_started, 3)
        try:
            phase_started = time.perf_counter()
            plan = build_rule_plan(ref, episode, masks)
            phase["rule_planning_s"] = round(time.perf_counter() - phase_started, 3)
            _write_json(paths_out["plan"], plan.to_dict())

            record = _base_record(ref, plan, source_paths.to_dict())
            record["input_config"] = inputs.for_record(ref.dataset) if inputs else None
            record["validation_mode"] = (
                "strict" if strict_validation else "audit_only"
            )
            if not plan.eligibility.get("eligible"):
                record["status"] = "ineligible"
                record["success"] = False
                record["timing"] = {
                    **phase,
                    "total_s": round(time.perf_counter() - started, 3),
                }
                _write_episode_record(layout, record)
                return record

            phase_started = time.perf_counter()
            visual_manifest = build_storyboards(
                episode, masks, source_paths, plan.keyframes, paths_out["visual"]
            )
            phase["visual_build_s"] = round(time.perf_counter() - phase_started, 3)
            _write_json(paths_out["visual"] / "visual_manifest.json", visual_manifest)
        finally:
            masks.close()

        user = render_user(plan, visual_manifest)
        request = {
            "profile": PROFILE,
            "dataset": ref.dataset,
            "episode_idx": ref.episode_idx,
            "model": client.model if client else None,
            "reasoning_effort": client.reasoning_effort if client else None,
            "prompt_file": str(prompt_path(ref.dataset)),
            "prompt_sha256": prompt_sha256(ref.dataset),
            "system": system,
            "user": user,
            "images": [
                visual_manifest["images"][name]["path"] for name in MODEL_INPUT_IMAGES
            ],
            "candidate_slot_ids": [
                row["slot_id"] for row in model_task_order(ref.dataset, plan.candidates)
            ],
            **_model_input_options(ref.dataset),
        }
        _write_json(paths_out["request"], request)
        record["annotation_provenance"] = {
            name: request[name]
            for name in ("model", "reasoning_effort", "prompt_file", "prompt_sha256")
        }

        if client is None:
            record["status"] = "dry_run"
            record["success"] = False
            record["planned_candidates"] = plan.candidates
            record["visual_manifest"] = visual_manifest
            record["timing"] = {
                **phase,
                "total_s": round(time.perf_counter() - started, 3),
            }
            _write_episode_record(layout, record)
            return record

        content = _model_content(ref.dataset, user, map(Path, request["images"]))
        print(
            f"    {ref.key} calling {client.model} effort={client.reasoning_effort} "
            f"slots={len(plan.candidates)} ...",
            flush=True,
        )
        phase_started = time.perf_counter()
        reply, call_meta = client.complete_json_with_meta(
            system=system,
            content=content,
            max_completion_tokens=max_completion_tokens,
        )
        phase["model_call_s"] = round(time.perf_counter() - phase_started, 3)
        call_artifact = {**request, "reply": reply, "telemetry": call_meta}
        _write_json(paths_out["call"], call_artifact)

        phase_started = time.perf_counter()
        result = reconcile_and_validate(
            reply,
            plan.candidates,
            visual_manifest=visual_manifest,
            strict_validation=strict_validation,
        )
        phase["validation_s"] = round(time.perf_counter() - phase_started, 3)
        for key in (
            "qa_pairs", "reserve_pairs", "rejected_pairs", "refused_pairs", "missing_slot_ids",
            "unknown_slot_ids", "duplicate_slot_ids", "episode_notes",
            "object_inventory_complete", "action_target_audit", "faults",
            "unnumbered_objects", "audit_findings",
            "validation_mode",
        ):
            record[key] = result[key]
        record["validation_counts"] = result["counts"]
        delivered = result["counts"]["kept"]
        operation_delivered = result["counts"]["delivered_operation"]
        scene_delivered = result["counts"]["delivered_scene"]
        record["delivery_status"] = (
            "target_met" if operation_delivered == 6 and scene_delivered == 6
            else "within_evidence_soft_range"
            if operation_delivered >= 5 and scene_delivered >= 5
            else "evidence_limited"
        )
        record["status"] = (
            "complete"
            if operation_delivered >= 5 and scene_delivered >= 5
            else "partial"
        )
        record["success"] = delivered > 0
        record["model_call"] = {
            "provider": client.provider,
            "requested_model": client.model,
            "reasoning_effort": client.reasoning_effort,
            **call_meta,
        }
        record["visual_manifest"] = visual_manifest
        record["timing"] = {
            **phase,
            "total_s": round(time.perf_counter() - started, 3),
        }
        _write_episode_record(layout, record)
        print(
            f"    {ref.key} {record['status']} kept={delivered}/"
            f"{len(plan.candidates)} in {record['timing']['total_s']:.1f}s",
            flush=True,
        )
        return record
    except Exception as exc:  # one episode must not erase the other canaries
        elapsed = round(time.perf_counter() - started, 3)
        error = {
            "schema_version": SCHEMA_VERSION,
            "profile": PROFILE,
            "dataset": ref.dataset,
            "episode_idx": ref.episode_idx,
            "episode_key": ref.key,
            "status": "pipeline_error",
            "success": False,
            "source": source_paths.to_dict() if source_paths else None,
            "input_config": inputs.for_record(ref.dataset) if inputs else None,
            "validation_mode": "strict" if strict_validation else "audit_only",
            "eligibility": plan.eligibility if plan else None,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "timing": {**phase, "total_s": elapsed},
        }
        diagnostic = {**error, "traceback": traceback.format_exc()}
        _write_json(paths_out["error"], diagnostic)
        _write_episode_record(layout, error)
        print(f"    {ref.key} failed after {elapsed:.1f}s: {type(exc).__name__}: {exc}", flush=True)
        return error


def _write_indexes(layout: config.Layout, records: list[dict[str, Any]]) -> None:
    ordered = sorted(records, key=lambda row: (row.get("dataset", ""), row.get("episode_idx", -1)))
    summaries = []
    for record in ordered:
        summaries.append({
            "dataset": record.get("dataset"),
            "episode_idx": record.get("episode_idx"),
            "episode_key": record.get("episode_key"),
            "status": record.get("status"),
            "success": record.get("success"),
            "planned": (record.get("quota_status") or {}).get("planned_total", 0),
            "kept": len(record.get("qa_pairs") or []),
            "reserve": len(record.get("reserve_pairs") or []),
            "operation_kept": sum(
                row.get("task_family") == "spatial_operation_instruction"
                for row in record.get("qa_pairs") or []
            ),
            "scene_kept": sum(
                row.get("task_family") == "spatial_relation_qa"
                for row in record.get("qa_pairs") or []
            ),
            "rejected": len(record.get("rejected_pairs") or []),
            "model_accepted_without_post_validation": int(
                (record.get("validation_counts") or {}).get(
                    "model_accepted_without_post_validation", 0
                ) or 0
            ),
            "refused": len(record.get("refused_pairs") or []),
            "planning_refused": len(record.get("planning_refusals") or []),
            "object_inventory_complete": record.get("object_inventory_complete"),
            "mask_faults": len(record.get("faults") or []),
            "unnumbered_objects": len(record.get("unnumbered_objects") or []),
            "elapsed_s": (record.get("timing") or {}).get("total_s"),
            "model_call_s": (record.get("timing") or {}).get("model_call_s"),
            "path": str(_episode_paths(layout, EpisodeRef(record["dataset"], record["episode_idx"]))["instruction"]),
        })
    _write_json(layout.instructions / "index.json", {
        "schema": "spatial_qa_v4_index_v1",
        "episodes": summaries,
    })
    _write_json(layout.root / "annotations" / "index.json", {
        "schema_version": "spatial_qa_delivery_index_v1",
        "record_schema_version": DELIVERY_SCHEMA_VERSION,
        "path_base": "run_root",
        "episodes": [{
            "dataset": row["dataset"], "episode_idx": row["episode_idx"],
            "episode_key": row["episode_key"], "status": row["status"],
            "success": row["success"], "qa_count": row["kept"],
            "path": delivery_path(layout.root, row["dataset"], row["episode_idx"]).relative_to(layout.root).as_posix(),
        } for row in summaries],
    })
    _write_index_md(layout, ordered)


def _append_pair_markdown(out: list[str], pair: dict[str, Any]) -> None:
    category = CATEGORY_ZH.get(str(pair.get("category")), str(pair.get("category") or "未知类别"))
    slot_id = str(pair.get("slot_id") or "unknown")
    subtype = str(pair.get("subtype") or "unknown")
    out.append(f"- **{category}** `{slot_id}` · `{subtype}`")

    question_zh = pair.get("question_zh")
    answer_zh = pair.get("answer_zh")
    question_en = pair.get("question_en")
    answer_en = pair.get("answer_en")
    if question_zh:
        out.append(f"  - **问：** {question_zh}")
    if answer_zh:
        out.append(f"  - **答：** {answer_zh}")
    if question_en:
        out.append(f"  - **Q:** {question_en}")
    if answer_en:
        out.append(f"  - **A:** {answer_en}")

    options_en = pair.get("options_en") or []
    options_zh = pair.get("options_zh") or []
    if options_en:
        out.append("  - **选项：**")
        for option_index, option_en in enumerate(options_en):
            option_zh = options_zh[option_index] if option_index < len(options_zh) else None
            if option_zh:
                out.append(f"    - {option_zh} / {option_en}")
            else:
                out.append(f"    - {option_en}")
        if pair.get("correct_option"):
            out.append(f"  - **正确选项：** `{pair['correct_option']}`")

    rationale_zh = pair.get("rationale_zh")
    rationale_en = pair.get("rationale_en")
    if rationale_zh:
        out.append(f"  - **推理：** {rationale_zh}")
    if rationale_en:
        out.append(f"  - **Rationale:** {rationale_en}")


def _tally(rows: Iterable[str]) -> str:
    """``a 3 · b 1`` -- a counted breakdown, commonest first, empty rendered as ``无``."""
    counted = Counter(rows)
    if not counted:
        return "无"
    return " · ".join(
        f"{name} {count}"
        for name, count in sorted(counted.items(), key=lambda item: (-item[1], item[0]))
    )


def _summary_markdown(records: list[dict[str, Any]]) -> list[str]:
    """A reviewer's first screen: what came out of this run, before the pairs themselves.

    Everything here is recomputed from the episode records rather than carried along
    from the runner, so a rebuilt index (``--revalidate``, a re-translate) reports the
    files actually on disk instead of whatever the original run happened to believe.
    """
    pairs = [pair for record in records for pair in record.get("qa_pairs") or []]
    taxonomy = [
        (str((pair.get("taxonomy") or {}).get("category") or "?"),
         str((pair.get("taxonomy") or {}).get("subcategory") or "?"))
        for pair in pairs
    ]
    mcq = [pair for pair in pairs if pair.get("question_format") == "multiple_choice"]
    translated = sum(1 for pair in pairs if pair.get("question_en") and pair.get("question_zh"))
    average = f" · 平均每集 {len(pairs) / len(records):.1f} 条" if records else ""
    # Deliberately an h3: ``export_pdf`` treats every h2 as an episode, giving it a page
    # break and a contents row, and an extra row there would shift every caption in the
    # contents table by one.  A summary belongs on the cover anyway.
    lines = [
        "### 标注情况统计",
        "",
        f"- 数据集：{_tally(str(record.get('dataset') or '?') for record in records)}"
        f"（共 {len(records)} 个 episode）",
        f"- episode 状态：{_tally(str(record.get('status') or '?') for record in records)}",
        f"- 交付状态：{_tally(str(record.get('delivery_status') or '?') for record in records)}",
        f"- QA 总数：{len(pairs)} 条{average}",
    ]
    for section, title in (("2.1", "2.1 空间操作指令"), ("2.2", "2.2 空间关系 QA")):
        rows = [f"{cat}/{sub}" for cat, sub in taxonomy if cat.startswith(section)]
        lines.append(f"- {title}：{len(rows)} 条 —— {_tally(rows)}")
    lines.extend([
        f"- 选择题：{len(mcq)} 条，正确选项分布 "
        f"{_tally(str(pair.get('correct_option') or '?') for pair in mcq)}",
        f"- 未交付：规划期拒绝 "
        f"{sum(len(record.get('planning_refusals') or []) for record in records)} · "
        f"模型拒答 {sum(len(record.get('refused_pairs') or []) for record in records)} · "
        f"校验驳回 {sum(len(record.get('rejected_pairs') or []) for record in records)} · "
        f"备选未用 {sum(len(record.get('reserve_pairs') or []) for record in records)}",
        f"- 校验发现：{_tally(str(finding.get('code') or '?') for pair in pairs for finding in pair.get('findings') or [])}",
        f"- 中文翻译：{translated}/{len(pairs)} 条已翻译",
        "",
    ])
    return lines


def _write_index_md(layout: config.Layout, records: list[dict[str, Any]]) -> None:
    operation_count = sum(
        pair.get("task_family") == "spatial_operation_instruction"
        for record in records
        for pair in record.get("qa_pairs") or []
    )
    relation_count = sum(
        pair.get("task_family") == "spatial_relation_qa"
        for record in records
        for pair in record.get("qa_pairs") or []
    )
    complete_count = sum(record.get("status") == "complete" for record in records)
    partial_count = sum(record.get("status") == "partial" for record in records)
    out = [
        f"# Spatial instruction QA — {layout.run_tag}",
        "",
        f"{len(records)} episodes：{operation_count} 条 2.1 空间操作指令，"
        f"{relation_count} 条 2.2 空间关系 QA；{complete_count} 个 complete，"
        f"{partial_count} 个 partial。",
        "",
        "中文为翻译交付文本，英文为模型生成的原始标注文本。",
        "",
        *_summary_markdown(records),
    ]

    for record in records:
        dataset = str(record.get("dataset") or "unknown")
        episode_idx = int(record.get("episode_idx") or 0)
        qa_pairs = record.get("qa_pairs") or []
        operation_pairs = [
            pair
            for pair in qa_pairs
            if pair.get("task_family") == "spatial_operation_instruction"
        ]
        relation_pairs = [
            pair
            for pair in qa_pairs
            if pair.get("task_family") == "spatial_relation_qa"
        ]
        original = str(record.get("original_instruction") or "")
        original = " ".join(original.split()).replace("`", "\\`")
        out.extend([
            f"## episode {episode_idx}",
            "",
            f"- dataset: `{dataset}`",
            f"- original: `{original}`",
            f"- status: `{record.get('status') or 'unknown'}` · "
            f"2.1: {len(operation_pairs)} · 2.2: {len(relation_pairs)}",
            "",
            "| Paired storyboard (uploaded to the model) |",
            "| --- |",
            f'| <img src="../visual/{dataset}/episode_{episode_idx:06d}/paired_storyboard.jpg" width="860"> |',
            "",
        ])

        for family, pairs in (
            ("spatial_operation_instruction", operation_pairs),
            ("spatial_relation_qa", relation_pairs),
        ):
            out.extend([f"### {FAMILY_ZH[family]}", ""])
            if not pairs:
                out.extend(["- 未产出。", ""])
                continue
            for pair in pairs:
                _append_pair_markdown(out, pair)
            out.append("")

    layout.instructions.mkdir(parents=True, exist_ok=True)
    (layout.instructions / "index.md").write_text(
        "\n".join(out).rstrip() + "\n", encoding="utf-8"
    )


def _record_paths(layout: config.Layout) -> list[Path]:
    return sorted(layout.instructions.glob("*/*_spatial_qa_v4.json"))


def _translation_sidecar_path(
    layout: config.Layout, record: dict[str, Any]
) -> Path:
    dataset = str(record.get("dataset") or "unknown")
    return (
        layout.translation
        / dataset
        / f"episode_{int(record['episode_idx']):06d}_translation.json"
    )


def _restore_delivery_translations(
    record: dict[str, Any], previous_pairs: list[dict[str, Any]]
) -> int:
    """Restore post-annotation Chinese when revalidation keeps identical English."""
    previous_by_slot = {
        str(pair.get("slot_id")): pair
        for pair in previous_pairs
        if pair.get("slot_id")
    }
    preserved = 0
    for pair in record.get("qa_pairs") or []:
        previous = previous_by_slot.get(str(pair.get("slot_id")))
        if not previous:
            continue
        for field in ("question", "answer", "rationale"):
            if pair.get(f"{field}_en") != previous.get(f"{field}_en"):
                continue
            chinese = previous.get(f"{field}_zh")
            if isinstance(chinese, str) and chinese.strip():
                pair[f"{field}_zh"] = chinese
                preserved += 1
        if pair.get("options_en") == previous.get("options_en"):
            options_zh = previous.get("options_zh")
            if isinstance(options_zh, list) and len(options_zh) == len(
                pair.get("options_en") or []
            ):
                pair["options_zh"] = list(options_zh)
                preserved += sum(
                    isinstance(value, str) and bool(value.strip())
                    for value in options_zh
                )
    return preserved


def cmd_translate(args: Any) -> int:
    """Translate a completed V4 run and inject additive Chinese delivery fields."""
    layout = config.resolve_run(args.run_tag)
    paths = _record_paths(layout)
    if not paths:
        raise SystemExit(f"no V4 instruction records found under {layout.instructions}")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    client = LlmClient(
        provider=config.TRANSLATE_PROVIDER,
        model=config.TRANSLATE_MODEL,
        reasoning_effort=config.TRANSLATE_REASONING_EFFORT,
    )
    glossary_path = layout.translation / "glossary.json"
    glossary = translate_mod.build_glossary(
        records,
        client,
        existing=translate_mod.load_glossary(glossary_path),
        force=bool(getattr(args, "force", False)),
    )
    _write_json(glossary_path, glossary)

    written = 0
    for path, record in zip(paths, records):
        stage = translate_mod.translate_record(
            record,
            glossary,
            client,
            force=bool(getattr(args, "force", False)),
        )
        _write_json(_translation_sidecar_path(layout, record), stage)
        written += translate_mod.inject(record, stage)
        _write_episode_record(layout, record)

    _write_indexes(layout, records)
    translated_fields = sum(
        1
        for record in records
        for pair in record.get("qa_pairs") or []
        for field in ("question_zh", "answer_zh", "rationale_zh")
        if isinstance(pair.get(field), str) and pair[field].strip()
    ) + sum(
        1
        for record in records
        for pair in record.get("qa_pairs") or []
        for value in pair.get("options_zh") or []
        if isinstance(value, str) and value.strip()
    )
    pending_fields = sum(
        len(translate_mod._pending(record, force=False)) for record in records
    )
    meta_path = layout.root / "run_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["translation"] = {
            "provider": client.provider,
            "model": client.model,
            "written_this_pass": written,
            "translated_fields": translated_fields,
            "pending_fields": pending_fields,
            "records": len(records),
            "glossary_missing": glossary.get("missing") or [],
            "usage": client.usage(),
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        _write_json(meta_path, meta)
    print(f"translated {written} V4 fields across {len(records)} episodes")
    return 0


# A record in one of these states has been answered and is never requested again:
# re-running would spend money to obtain the answer already on disk.
#
# ``pipeline_error`` is deliberately NOT here. Within a single pass an episode still
# gets exactly one attempt -- no retry loop, no escalating backoff -- but a pass that
# died against a throttled gateway must be recoverable, and 2436 of the 2443 failures
# in the first 10k fractal run were "Too many requests", i.e. the request never
# reached the model at all. Treating that as a finished annotation threw away work
# that one later attempt gets back for free.
RESUMABLE_DONE_STATUSES = frozenset({"complete", "partial", "ineligible"})


def _finished_record(layout: config.Layout, ref: EpisodeRef) -> dict[str, Any] | None:
    """The stored record for ``ref`` if a previous run already completed it."""
    path = _episode_paths(layout, ref)["instruction"]
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if record.get("status") not in RESUMABLE_DONE_STATUSES:
        return None
    return record


def run(
    refs: list[EpisodeRef],
    layout: config.Layout,
    *,
    client: LlmClient | None,
    workers: int,
    max_completion_tokens: int | None = None,
    strict_validation: bool = False,
    resume: bool = True,
    inputs: InputConfig | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    systems = {
        dataset: render_system(dataset)
        for dataset in sorted({ref.dataset for ref in refs})
    }
    done: list[dict[str, Any]] = []
    todo: list[EpisodeRef] = []
    for ref in refs:
        record = _finished_record(layout, ref) if resume else None
        if record is not None:
            expected = resolve_source(ref, inputs).to_dict()
            previous = record.get("source") or {}
            if not isinstance(previous, dict):
                previous = {}
            if any(
                not isinstance(previous.get(key), str)
                or Path(previous[key]).resolve() != Path(expected[key]).resolve()
                for key in ("annotation", "masks", "rgb_video")
            ) or previous.get("camera") != expected["camera"] or previous.get("multiview") != expected.get("multiview"):
                raise InputConfigError(
                    f"{ref.key}: source paths differ from this run's completed record; "
                    "use a new --run-tag for changed datasets"
                )
        (done.append(record) if record is not None else todo.append(ref))
    for record in done:
        write_delivery(layout.root, record)
    if done:
        print(
            f"resume: {len(done)} episode(s) already finished in this run_tag, "
            f"{len(todo)} to annotate",
            flush=True,
        )
    if workers <= 1:
        fresh = [
            _annotate_one(
                ref, layout, client=client, system=systems[ref.dataset],
                max_completion_tokens=max_completion_tokens,
                strict_validation=strict_validation,
                inputs=inputs,
            )
            for ref in todo
        ]
    else:
        fresh = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {
                pool.submit(
                    _annotate_one, ref, layout, client=client,
                    system=systems[ref.dataset],
                    max_completion_tokens=max_completion_tokens,
                    strict_validation=strict_validation,
                    inputs=inputs,
                ): ref
                for ref in todo
            }
            for future in as_completed(pending):
                fresh.append(future.result())
    # `fresh` is what this process paid for; the caller reports cost from it alone,
    # while the indexes and the delivery counts must describe every episode asked for.
    records = done + fresh
    _write_indexes(layout, records)
    return records, fresh


def _aggregate_usage(records: list[dict[str, Any]]) -> dict[str, int]:
    keys = ("prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens", "total_tokens")
    return {
        key: sum(
            int(((record.get("model_call") or {}).get("usage") or {}).get(key, 0) or 0)
            for record in records
        )
        for key in keys
    }


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 3) if values else None


def _run_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "episodes": len(records),
        "complete": sum(row.get("status") == "complete" for row in records),
        "partial": sum(row.get("status") == "partial" for row in records),
        "ineligible": sum(row.get("status") == "ineligible" for row in records),
        "pipeline_error": sum(row.get("status") == "pipeline_error" for row in records),
        "qa_pairs_kept": sum(len(row.get("qa_pairs") or []) for row in records),
        "qa_pairs_reserve": sum(len(row.get("reserve_pairs") or []) for row in records),
        "qa_pairs_rejected": sum(len(row.get("rejected_pairs") or []) for row in records),
        "qa_pairs_model_accepted_without_post_validation": sum(
            int((row.get("validation_counts") or {}).get(
                "model_accepted_without_post_validation", 0
            ) or 0)
            for row in records
        ),
        "qa_pairs_model_refused": sum(len(row.get("refused_pairs") or []) for row in records),
        "qa_slots_rule_refused": sum(len(row.get("planning_refusals") or []) for row in records),
    }


def _ref_preview(refs: list[EpisodeRef], *, edge: int = 4) -> str:
    keys = [ref.key for ref in refs]
    if len(keys) <= edge * 2 + 1:
        return repr(keys)
    visible = [
        *keys[:edge],
        f"... {len(keys) - edge * 2} omitted ...",
        *keys[-edge:],
    ]
    return repr(visible)


def cmd_run(args: Any) -> int:
    inputs = None
    input_config_file = getattr(args, "input_config", None)
    if input_config_file:
        try:
            inputs = load_input_config(input_config_file)
        except InputConfigError as exc:
            raise SystemExit(f"V4 input configuration failed: {exc}") from exc
    episodes_file = getattr(args, "episodes_file", None)
    episode_spec = args.episodes
    if episodes_file:
        episode_path = Path(episodes_file).expanduser()
        try:
            episode_spec = episode_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SystemExit(
                f"cannot read --episodes-file {episode_path}: {exc}"
            ) from exc
    try:
        refs = parse_episode_refs(episode_spec)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    try:
        errors = preflight(refs, inputs=inputs)
    except InputConfigError as exc:
        raise SystemExit(f"V4 input preflight failed: {exc}") from exc
    if errors:
        raise SystemExit("V4 input preflight failed:\n- " + "\n- ".join(errors))

    layout = config.resolve_run(args.run_tag).ensure()
    client = None
    if not args.dry_run:
        client = LlmClient(
            provider=args.provider,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
        )
    workers = max(1, int(args.workers))
    strict_validation = bool(getattr(args, "strict_validation", False))
    resume = not bool(getattr(args, "no_resume", False))
    print(
        f"profile={PROFILE} run_tag={layout.run_tag} episode_count={len(refs)} "
        f"episodes={_ref_preview(refs)} workers={workers} dry_run={args.dry_run} "
        f"validation={'strict' if strict_validation else 'audit_only'} "
        f"resume={resume}",
        flush=True,
    )
    started = time.perf_counter()
    try:
        records, fresh = run(
            refs, layout, client=client, workers=workers,
            max_completion_tokens=getattr(args, "max_completion_tokens", None),
            strict_validation=strict_validation,
            resume=resume, inputs=inputs,
        )
    except InputConfigError as exc:
        raise SystemExit(f"V4 resume input mismatch: {exc}") from exc
    elapsed = time.perf_counter() - started
    total_times = [float(row["timing"]["total_s"]) for row in records if row.get("timing", {}).get("total_s") is not None]
    call_times = [float(row["timing"]["model_call_s"]) for row in records if row.get("timing", {}).get("model_call_s") is not None]
    datasets = sorted({ref.dataset for ref in refs})
    prompt_files = {dataset: str(prompt_path(dataset)) for dataset in datasets}
    prompt_hashes = {dataset: prompt_sha256(dataset) for dataset in datasets}
    meta = {
        "schema": "spatial_qa_v4_run_meta_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv,
        "profile": PROFILE,
        "run_tag": layout.run_tag,
        "input_config": inputs.to_dict() if inputs else None,
        "delivery_schema_version": DELIVERY_SCHEMA_VERSION,
        "episode_refs": [ref.key for ref in refs],
        "episodes_file": str(Path(episodes_file).expanduser().resolve()) if episodes_file else None,
        "dry_run": bool(args.dry_run),
        "workers": workers,
        "resume": resume,
        "episodes_reused_from_previous_run": len(records) - len(fresh),
        "episodes_annotated_this_pass": len(fresh),
        "validation_mode": "strict" if strict_validation else "audit_only",
        "prompt_file": prompt_files[datasets[0]] if len(datasets) == 1 else None,
        "prompt_sha256": prompt_hashes[datasets[0]] if len(datasets) == 1 else None,
        "prompt_files_by_dataset": prompt_files,
        "prompt_sha256_by_dataset": prompt_hashes,
        "provider": client.provider if client else None,
        "model": (
            client.model if client else (args.model or config.OPENAI_COMPATIBLE_MODEL)
        ),
        "reasoning_effort": (
            client.reasoning_effort if client else (
                args.reasoning_effort
                or config.OPENAI_COMPATIBLE_REASONING_EFFORT
            )
        ),
        "usage": _aggregate_usage(records),
        "usage_this_pass": _aggregate_usage(fresh),
        "timing": {
            "wall_s": round(elapsed, 3),
            "episode_total_mean_s": _mean(total_times),
            "model_call_mean_s": _mean(call_times),
            "model_call_count": len(call_times),
        },
        "counts": _run_counts(records),
    }
    _write_json(layout.root / "run_meta.json", meta)
    if inputs:
        _write_json(layout.pipeline / "input_config.resolved.json", inputs.to_dict())
    config.update_latest_link(layout)
    if client and not bool(getattr(args, "no_translate", False)):
        print("translating V4 delivery ...", flush=True)
        translate_args = type(
            "TranslateArgs",
            (),
            {"run_tag": layout.run_tag, "force": False},
        )()
        cmd_translate(translate_args)
    failed = [
        f"{row['dataset']}:{row['episode_idx']}"
        for row in records
        if row.get("status") == "pipeline_error"
    ]
    print(_end_banner(meta, records, fresh, failed, layout), flush=True)
    return 1 if failed else 0


# A run can be scrolled past, piped to a log, or killed halfway, so the last thing it
# prints is a fixed, greppable block rather than a sentence. RUN-END is the terminator
# to count on: exactly one per finished process, and its absence means the run died.
BANNER_RULE = "=" * 72


def _end_banner(
    meta: dict[str, Any],
    records: list[dict[str, Any]],
    fresh: list[dict[str, Any]],
    failed: list[str],
    layout: config.Layout,
) -> str:
    counts = meta["counts"]
    # Only `fresh` was paid for this pass; resumed episodes cost nothing to re-list.
    usage = meta["usage_this_pass"]
    reused = meta["episodes_reused_from_previous_run"]
    lines = [
        "",
        BANNER_RULE,
        "RUN-END",
        f"  run_tag              {meta['run_tag']}",
        f"  output               {layout.root}",
        f"  outcome              {'FAILED' if failed else 'OK'}",
        f"  episodes_requested   {len(meta['episode_refs'])}",
        f"  episodes_this_pass   {len(fresh)}",
        f"  episodes_resumed     {reused}",
        f"  complete/partial     {counts['complete']}/{counts['partial']}",
        f"  ineligible/errors    {counts['ineligible']}/{counts['pipeline_error']}",
        f"  qa_pairs_kept        {counts['qa_pairs_kept']}",
        f"  wall_s               {meta['timing']['wall_s']}",
        "  -- billed this pass only --",
        f"  prompt_tokens        {usage['prompt_tokens']}",
        f"  cached_tokens        {usage['cached_tokens']}",
        f"  completion_tokens    {usage['completion_tokens']}",
        f"  total_tokens         {usage['total_tokens']}",
    ]
    if failed:
        lines.append(f"  failed_episodes      {','.join(failed)}")
    if reused or failed:
        lines.append(
            "  note                 re-running the same command annotates only what "
            "is unfinished, failures included"
        )
    lines += [BANNER_RULE, ""]
    return "\n".join(lines)


def cmd_validate(args: Any) -> int:
    """Reconcile stored replies, optionally running strict semantic diagnostics."""
    layout = config.resolve_run(args.run_tag)
    records: list[dict[str, Any]] = []
    for result_path in sorted(layout.instructions.glob("*/*_spatial_qa_v4.json")):
        record = json.loads(result_path.read_text(encoding="utf-8"))
        if record.get("status") in {"ineligible", "pipeline_error", "dry_run"}:
            write_delivery(layout.root, record)
            records.append(record)
            continue
        ref = EpisodeRef(str(record["dataset"]), int(record["episode_idx"]))
        paths = _episode_paths(layout, ref)
        plan_payload = json.loads(paths["plan"].read_text(encoding="utf-8"))
        call_payload = json.loads(paths["call"].read_text(encoding="utf-8"))
        previous_pairs = list(record.get("qa_pairs") or [])
        result = reconcile_and_validate(
            call_payload.get("reply") or {},
            plan_payload.get("candidates") or [],
            visual_manifest=record.get("visual_manifest"),
            strict_validation=bool(
                getattr(args, "strict_validation", False)
            ),
        )
        for key in (
            "qa_pairs", "reserve_pairs", "rejected_pairs", "refused_pairs", "missing_slot_ids",
            "unknown_slot_ids", "duplicate_slot_ids", "episode_notes",
            "object_inventory_complete", "action_target_audit", "faults",
            "unnumbered_objects", "audit_findings",
            "validation_mode",
        ):
            record[key] = result[key]
        record["validation_counts"] = result["counts"]
        record["schema_version"] = SCHEMA_VERSION
        operation_delivered = result["counts"]["delivered_operation"]
        scene_delivered = result["counts"]["delivered_scene"]
        record["delivery_status"] = (
            "target_met" if operation_delivered == 6 and scene_delivered == 6
            else "within_evidence_soft_range"
            if operation_delivered >= 5 and scene_delivered >= 5
            else "evidence_limited"
        )
        record["status"] = (
            "complete"
            if operation_delivered >= 5 and scene_delivered >= 5
            else "partial"
        )
        record["success"] = result["counts"]["kept"] > 0
        if record.get("translation"):
            preserved = _restore_delivery_translations(record, previous_pairs)
            record["translation"]["preserved_after_validation"] = preserved
            record["translation"]["pending_after_validation"] = len(
                translate_mod._pending(record, force=False)
            )
        _write_episode_record(layout, record)
        records.append(record)
    _write_indexes(layout, records)
    meta_path = layout.root / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["counts"] = _run_counts(records)
    meta["validation_mode"] = (
        "strict" if bool(getattr(args, "strict_validation", False))
        else "audit_only"
    )
    meta["last_revalidated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _write_json(meta_path, meta)
    mode = "strict validation" if bool(
        getattr(args, "strict_validation", False)
    ) else "audit-only reconciliation (no semantic post-validation)"
    print(
        f"reconciled {len(records)} V4 episodes using {mode}; "
        f"zero API calls -> {layout.root}"
    )
    return 0
