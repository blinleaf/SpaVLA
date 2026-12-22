"""Fail-closed provenance checks for the formal Stage-B VQA stream."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .vqa_catalog import load_and_validate_mix


_TRAIN_PARTITIONS = {"train", "train_static", "sft_train", "train_corpus"}
_HELDOUT_NAME = re.compile(
    r"(?:^|[_.-])(?:test|testing|eval|evaluation|val|validation)(?:$|[_.-])",
    re.IGNORECASE,
)


def _sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _is_below(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _manifest_inputs(manifest: dict[str, Any]) -> list[Path]:
    result: list[Path] = []
    for key in ("source_annotation", "annotation"):
        if manifest.get(key):
            result.append(Path(manifest[key]).expanduser().resolve())
    for value in manifest.get("input_files", []) or []:
        path = value.get("path") if isinstance(value, dict) else value
        if path:
            result.append(Path(path).expanduser().resolve())
    return result


def audit_training_source_provenance(
    config_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Verify every formal source is train/SFT and outside the benchmark tree."""

    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    policy = config.get("contamination") or {}
    benchmark_root = Path(policy["benchmark_root"]).expanduser().resolve()
    if policy.get("source_path_policy") != "forbid_descendant_of_benchmark_root":
        raise ValueError("formal mix must forbid training inputs under benchmark_root")
    if policy.get("missing_benchmark_gate_policy") != "block_formal_training":
        raise ValueError("formal mix must block when a requested benchmark gate is missing")

    failures: list[str] = []
    source_reports: dict[str, Any] = {}
    for source_name, source in config["sources"].items():
        partition = str(source.get("partition", ""))
        if partition not in _TRAIN_PARTITIONS:
            failures.append(
                f"{source_name}: partition {partition!r} is not an allowed training partition"
            )
        manifest_path = Path(
            source.get("catalog_manifest")
            or Path(config["output_root"])
            / "sources"
            / source_name
            / "manifest.json"
        ).expanduser().resolve()
        if not manifest_path.is_file():
            failures.append(f"{source_name}: source manifest is missing: {manifest_path}")
            source_reports[source_name] = {
                "partition": partition,
                "manifest": str(manifest_path),
                "status": "missing_manifest",
            }
            continue
        with manifest_path.open() as handle:
            manifest = json.load(handle)
        inputs = _manifest_inputs(manifest)
        # Also record declared roots. They are useful evidence even for source
        # builders whose manifest stores only file fingerprints.
        for key in ("annotation", "root", "annotation_root"):
            if source.get(key):
                inputs.append(Path(source[key]).expanduser().resolve())
        deduplicated = list(dict.fromkeys(inputs))
        for path in deduplicated:
            if _is_below(path, benchmark_root):
                failures.append(
                    f"{source_name}: training input is under benchmark root: {path}"
                )
            if path.suffix and _HELDOUT_NAME.search(path.name):
                failures.append(
                    f"{source_name}: held-out split token appears in input filename: {path}"
                )

        # Builders with explicit split metadata must prove the split rather
        # than relying only on the filename guard.
        if source_name == "sat":
            allowed = set(manifest.get("allowed_splits", []))
            if allowed != {"train", "static"}:
                failures.append(f"sat: unexpected allowed_splits={sorted(allowed)}")
            excluded = set(manifest.get("explicitly_excluded_splits", []))
            if not {"test", "val", "validation"}.issubset(excluded):
                failures.append("sat: test/val/validation are not explicitly excluded")
        if source_name in {"refcoco", "refcocog"} and manifest.get(
            "allowed_split"
        ) != "train":
            failures.append(f"{source_name}: manifest is not train-only")

        source_reports[source_name] = {
            "partition": partition,
            "manifest": str(manifest_path),
            "manifest_sha256": _sha256(manifest_path),
            "input_count": len(deduplicated),
            "inputs": [str(value) for value in deduplicated],
            "status": "checked",
        }

    # Historical replay is training provenance too. It must not provide a
    # backdoor around the source path gate.
    replay_inputs = []
    for source in config["legacy_v4_replay"]["sources"]:
        path = Path(source["path"]).expanduser().resolve()
        replay_inputs.append(str(path))
        if _is_below(path, benchmark_root):
            failures.append(f"legacy replay input is under benchmark root: {path}")
        if _HELDOUT_NAME.search(path.name):
            failures.append(f"legacy replay input looks held-out: {path}")

    report = {
        "schema_version": 1,
        "contract": "train_or_sft_sources_outside_benchmark_tree",
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "benchmark_root": str(benchmark_root),
        "sources": source_reports,
        "legacy_replay_inputs": replay_inputs,
        "failures": failures,
        "passed": not failures,
    }
    if output_path is not None:
        output = Path(output_path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.name}.tmp.{os.getpid()}")
        temporary.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, output)
    return report
