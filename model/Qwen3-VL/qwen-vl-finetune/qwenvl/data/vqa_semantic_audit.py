"""Semantic/data-contract audit for indexed VQA source catalogs."""

from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from .data_processor import _json_record_text_cost
from .sensenova_bbox import normalize_sensenova_bbox_record
from .spar_markers import is_spar_record, render_spar_markers, validate_spar_marker_record
from .vst_bbox import normalize_vst_bbox_record
from .vqa_catalog import choice_contract_issues
from .zip_image_store import get_zip_image_store


_QWEN_BOX_RE = re.compile(
    r"<\|box_start\|>\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*,\s*"
    r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*<\|box_end\|>"
)
_RAW_VST_BBOX_RE = re.compile(r"bbox_2d[\"']?\s*:\s*\[", re.IGNORECASE)
_UNIT_BOX_RE = re.compile(
    r"\[\s*(?:0(?:\.\d+)?|1(?:\.0+)?)\s*,\s*"
    r"(?:0(?:\.\d+)?|1(?:\.0+)?)\s*,\s*"
    r"(?:0(?:\.\d+)?|1(?:\.0+)?)\s*,\s*"
    r"(?:0(?:\.\d+)?|1(?:\.0+)?)\s*\]"
)
_EMPTY_AXIS_RE = re.compile(r"(?m)^\s*[A-D][.)]\s*(?:,|[^\n]*,\s*,|[^\n]*,\s*$)")


_CRITICAL_ISSUES = frozenset(
    {
        "invalid_json",
        "non_mapping_record",
        "no_image",
        "over_max_images",
        "placeholder_mismatch",
        "source_tag_mismatch",
        "capability_tag_mismatch",
        "missing_human_or_assistant",
        "raw_qwen_image_token",
        "legacy_box_token",
        "malformed_qwen_box_token",
        "out_of_range_qwen_box",
        "invalid_choice_letters",
        "duplicate_choice_text",
        "choice_answer_not_available",
        "spar_missing_official_type",
        "spar_marker_contract",
        "media_unreadable",
    }
)


def _resolve(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def _record_parts(record: Any) -> list[dict[str, Any]]:
    return record if isinstance(record, list) else [record]


def _record_images(record: Any) -> list[str]:
    result = []
    for part in _record_parts(record):
        values = part.get("image") or part.get("images") or []
        if isinstance(values, str):
            values = [values]
        result.extend(str(value) for value in values)
    return result


def _record_text(record: Any) -> str:
    return "\n".join(
        str(turn.get("value", ""))
        for part in _record_parts(record)
        for turn in part.get("conversations", []) or []
    )


def _brief(record: Any, capability: str, detail: str = "") -> dict[str, Any]:
    parts = _record_parts(record)
    text = _record_text(record).replace("\n", " ")
    return {
        "capability": capability,
        "id": str(parts[0].get("id", "")) if parts else "",
        "images": _record_images(record)[:3],
        "text": text[:500],
        "detail": detail[:500],
    }


def _push_sample(heap: list, record: Any, capability: str, limit: int) -> None:
    if limit <= 0:
        return
    parts = _record_parts(record)
    material = json.dumps(
        [capability, parts[0].get("id") if parts else None, _record_images(record)],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    score = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    item = (-score, json.dumps(record, ensure_ascii=False, separators=(",", ":")))
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif score < -heap[0][0]:
        heapq.heapreplace(heap, item)


def _audit_choices(
    part: dict[str, Any], capability: str, add_issue
) -> None:
    for name, detail in choice_contract_issues(part):
        add_issue(name, part, capability, detail)


def audit_indexed_vqa_manifest(
    manifest_path: str | Path,
    *,
    max_images: int = 8,
    model_max_length: int = 4096,
    media_samples_per_capability: int = 2,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path).expanduser().resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    source = str(manifest.get("source", ""))
    issue_counts: Counter[str] = Counter()
    issue_examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    capability_reports = {}
    samples: dict[str, list] = defaultdict(list)

    def add_issue(
        name: str,
        record: Any,
        capability: str,
        detail: str = "",
    ) -> None:
        issue_counts[name] += 1
        if len(issue_examples[name]) < 5:
            issue_examples[name].append(_brief(record, capability, detail))

    total_rows = 0
    for capability, raw_capability in manifest["capabilities"].items():
        rows_path = _resolve(root, raw_capability["unique_jsonl"])
        if rows_path is None or not rows_path.is_file():
            raise FileNotFoundError(rows_path)
        counts: Counter[str] = Counter()
        with rows_path.open("rb", buffering=8 << 20) as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                total_rows += 1
                counts["rows"] += 1
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    issue_counts["invalid_json"] += 1
                    if len(issue_examples["invalid_json"]) < 5:
                        issue_examples["invalid_json"].append(
                            {"capability": capability, "line": line_number, "detail": str(exc)}
                        )
                    continue
                parts = _record_parts(record)
                if not parts or any(not isinstance(part, dict) for part in parts):
                    add_issue("non_mapping_record", record, capability)
                    continue
                images = _record_images(record)
                text = _record_text(record)
                placeholders = text.count("<image>")
                counts[f"images_{len(images)}"] += 1
                if not images:
                    add_issue("no_image", record, capability)
                if len(images) > int(max_images):
                    add_issue("over_max_images", record, capability)
                if placeholders != len(images):
                    add_issue(
                        "placeholder_mismatch",
                        record,
                        capability,
                        f"placeholders={placeholders}, images={len(images)}",
                    )
                text_cost = _json_record_text_cost(record)
                proxy_cost = text_cost + 256 * len(images)
                counts["max_proxy_cost"] = max(counts["max_proxy_cost"], proxy_cost)
                if proxy_cost > int(model_max_length):
                    add_issue(
                        "proxy_over_model_max_length",
                        record,
                        capability,
                        f"proxy={proxy_cost}, max={model_max_length}",
                    )

                roles = {
                    str(turn.get("from", "")).casefold()
                    for part in parts
                    for turn in part.get("conversations", []) or []
                }
                if not roles.intersection({"human", "user"}) or not roles.intersection(
                    {"gpt", "assistant"}
                ):
                    add_issue("missing_human_or_assistant", record, capability)
                for part in parts:
                    marked_source = str(part.get("_spavla_source", ""))
                    marked_capability = str(part.get("_spavla_capability", ""))
                    if marked_source and marked_source != source:
                        add_issue(
                            "source_tag_mismatch",
                            record,
                            capability,
                            f"tag={marked_source!r}, manifest={source!r}",
                        )
                    if marked_capability and marked_capability != capability:
                        add_issue(
                            "capability_tag_mismatch",
                            record,
                            capability,
                            f"tag={marked_capability!r}",
                        )
                    _audit_choices(part, capability, add_issue)

                if "<|image_pad|>" in text or "<|vision_start|>" in text:
                    add_issue("raw_qwen_image_token", record, capability)
                if "<box>" in text or "</box>" in text:
                    add_issue("legacy_box_token", record, capability)
                starts = text.count("<|box_start|>")
                ends = text.count("<|box_end|>")
                parsed_boxes = list(_QWEN_BOX_RE.finditer(text))
                if starts != ends or starts != len(parsed_boxes):
                    add_issue(
                        "malformed_qwen_box_token",
                        record,
                        capability,
                        f"starts={starts}, ends={ends}, parsed={len(parsed_boxes)}",
                    )
                for match in parsed_boxes:
                    x1, y1, x2, y2 = (int(value) for value in match.groups())
                    if (
                        not (0 <= x1 <= x2 <= 1000)
                        or not (0 <= y1 <= y2 <= 1000)
                    ):
                        add_issue(
                            "out_of_range_qwen_box", record, capability, str(match.groups())
                        )

                if source == "spar":
                    for part in parts:
                        if not part.get("type"):
                            add_issue("spar_missing_official_type", record, capability)
                        try:
                            validate_spar_marker_record(part, len(_record_images(part)))
                        except (TypeError, ValueError, AssertionError) as exc:
                            add_issue(
                                "spar_marker_contract", record, capability, str(exc)
                            )
                    if re.search(r"\(\s*bbox\s*\)", text, re.IGNORECASE):
                        issue_counts["spar_prompt_bbox_normalized_at_load"] += 1
                    if _EMPTY_AXIS_RE.search(text):
                        issue_counts["spar_empty_axis_normalized_at_load"] += 1
                if source == "vst" and _RAW_VST_BBOX_RE.search(text):
                    issue_counts["vst_bbox_normalized_at_load"] += 1
                if source == "sensenova" and _UNIT_BOX_RE.search(text):
                    try:
                        _, converted = normalize_sensenova_bbox_record(record)
                        issue_counts["sensenova_bbox_normalized_at_load"] += converted
                    except ValueError as exc:
                        add_issue(
                            "sensenova_bbox_contract", record, capability, str(exc)
                        )

                _push_sample(
                    samples[capability], record, capability, media_samples_per_capability
                )

        declared = int(
            raw_capability.get(
                "unique_rows", raw_capability.get("unique_option_variants", 0)
            )
        )
        if counts["rows"] != declared:
            issue_counts["manifest_unique_row_mismatch"] += 1
            issue_examples["manifest_unique_row_mismatch"].append(
                {
                    "capability": capability,
                    "declared": declared,
                    "observed": counts["rows"],
                }
            )
        capability_reports[capability] = dict(counts)

    # Decode a deterministic sample from every capability. For SPAR this also
    # runs the real marker renderer; for VST it executes the bbox conversion
    # with the original image dimensions.
    media_root = Path(manifest["media_root"]).expanduser().resolve()
    image_index = _resolve(root, manifest.get("image_archive_index"))
    store = get_zip_image_store(image_index) if image_index else None
    media_checked = 0
    for capability, heap in samples.items():
        raw_capability = manifest["capabilities"][capability]
        cap_media_root = _resolve(
            root, raw_capability.get("media_root") or str(media_root)
        )
        cap_index = _resolve(
            root,
            raw_capability.get("image_archive_index")
            or (str(image_index) if image_index else None),
        )
        cap_store = get_zip_image_store(cap_index) if cap_index else store
        for _, serialized in heap:
            record = json.loads(serialized)
            record_parts = _record_parts(record)
            if any(
                str(part.get("_spavla_source", "")).casefold() == "vst"
                for part in record_parts
            ):
                canvas_index = cap_media_root / "vst_prompt_canvas_by_image.json"
                if canvas_index.is_file():
                    for part in record_parts:
                        part["_spavla_vst_bbox_canvas_index"] = str(canvas_index)
            inputs = []
            try:
                for value in _record_images(record):
                    if cap_store is not None:
                        image = cap_store.open_pil(value)
                        image.load()
                        inputs.append(image)
                    else:
                        path = Path(value).expanduser()
                        if not path.is_absolute():
                            path = cap_media_root / path
                        with Image.open(path) as image:
                            inputs.append(image.convert("RGB"))
                if source == "spar" and any(is_spar_record(part) for part in record_parts):
                    render_spar_markers(record_parts[0], inputs)
                normalize_vst_bbox_record(record_parts[0], inputs)
                normalize_sensenova_bbox_record(record_parts[0])
                media_checked += len(inputs)
            except Exception as exc:
                add_issue("media_unreadable", record, capability, str(exc))

    critical_counts = {
        name: count
        for name, count in issue_counts.items()
        if name in _CRITICAL_ISSUES and count
    }
    warning_counts = {
        name: count
        for name, count in issue_counts.items()
        if name not in _CRITICAL_ISSUES and count
    }
    return {
        "schema_version": 1,
        "contract": "indexed_vqa_semantic_and_visual_contract_audit",
        "manifest": str(manifest_path),
        "source": source,
        "total_unique_rows": total_rows,
        "media_samples_checked": media_checked,
        "model_max_length": int(model_max_length),
        "max_images": int(max_images),
        "passed": not critical_counts,
        "critical_issues": critical_counts,
        "warnings_and_runtime_normalizations": warning_counts,
        "issue_examples": dict(issue_examples),
        "capabilities": capability_reports,
    }


def write_audit_report(reports: list[dict[str, Any]], output_json: str | Path) -> None:
    output_json = Path(output_json).expanduser().resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "contract": "all_stage2_vqa_sources_semantic_audit",
        "passed": all(report["passed"] for report in reports),
        "sources": reports,
    }
    output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    output_md = output_json.with_suffix(".md")
    lines = [
        "# Stage-2 VQA semantic contract audit",
        "",
        "| Source | Unique rows | Media checked | Critical | Warnings/normalizations | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for report in reports:
        critical = sum(report["critical_issues"].values())
        warnings = sum(report["warnings_and_runtime_normalizations"].values())
        lines.append(
            f"| {report['source']} | {report['total_unique_rows']:,} | "
            f"{report['media_samples_checked']:,} | {critical:,} | {warnings:,} | "
            f"{'PASS' if report['passed'] else 'FAIL'} |"
        )
    for report in reports:
        lines.extend(["", f"## {report['source']}", ""])
        if report["critical_issues"]:
            lines.append("Critical issues:")
            lines.append("")
            for name, count in sorted(report["critical_issues"].items()):
                lines.append(f"- `{name}`: {count:,}")
        else:
            lines.append("No critical contract issue was found.")
        if report["warnings_and_runtime_normalizations"]:
            lines.extend(["", "Warnings/runtime normalization:", ""])
            for name, count in sorted(
                report["warnings_and_runtime_normalizations"].items()
            ):
                lines.append(f"- `{name}`: {count:,}")
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
