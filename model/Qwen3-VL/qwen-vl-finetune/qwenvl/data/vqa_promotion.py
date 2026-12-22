"""Fail-closed promotion of an audited VQA candidate into the train registry."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from .vqa_catalog import load_and_validate_mix


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stage_evidence(
    source: Path, candidate_dir: Path, canonical_name: str
) -> tuple[Path, str]:
    """Keep the selected evidence inside the directory being promoted.

    A candidate may contain an older report from an earlier failed gate. Keep
    that report under a content-addressed ``superseded`` name, then atomically
    install the report that actually passed. This makes every path recorded in
    the final gate remain valid after the candidate directory is renamed.
    """

    source = source.resolve()
    source_sha = _sha256(source)
    canonical = candidate_dir / canonical_name
    if source == canonical.resolve():
        return canonical, source_sha
    if canonical.exists():
        existing_sha = _sha256(canonical)
        if existing_sha == source_sha:
            return canonical, source_sha
        archive = candidate_dir / (
            f"{canonical.stem}.superseded-{existing_sha[:12]}{canonical.suffix}"
        )
        if archive.exists():
            raise FileExistsError(archive)
        os.replace(canonical, archive)
    temporary = canonical.with_name(f".{canonical.name}.tmp.{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(temporary)
    shutil.copyfile(source, temporary)
    if _sha256(temporary) != source_sha:
        temporary.unlink()
        raise ValueError(f"evidence copy changed content: {source}")
    os.replace(temporary, canonical)
    return canonical, source_sha


def promote_audited_vqa_candidate(
    config_path: str | os.PathLike[str],
    candidate_manifest_path: str | os.PathLike[str],
    contamination_report_path: str | os.PathLike[str],
    provenance_report_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Atomically expose a candidate only after every requested gate passes."""

    config_path = Path(config_path).expanduser().resolve()
    candidate_manifest = Path(candidate_manifest_path).expanduser().resolve()
    contamination_path = Path(contamination_report_path).expanduser().resolve()
    provenance_path = Path(provenance_report_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    candidate = json.loads(candidate_manifest.read_text())
    contamination = json.loads(contamination_path.read_text())
    provenance = json.loads(provenance_path.read_text())
    candidate_sha = _sha256(candidate_manifest)
    config_sha = _sha256(config_path)

    failures = []
    if candidate.get("contract") != "stage2_vqa_exact_mix_v1":
        failures.append("candidate contract is not stage2_vqa_exact_mix_v1")
    if candidate.get("config_sha256") != config_sha:
        failures.append("candidate config fingerprint is stale")
    if int(candidate.get("target_exposures", -1)) != int(
        config["stream"]["vqa_samples"]
    ):
        failures.append("candidate does not contain the exact VQA exposure budget")
    if contamination.get("manifest_sha256") != candidate_sha:
        failures.append("contamination report does not fingerprint the candidate")
    if contamination.get("exact_leaks"):
        failures.append("candidate still contains exact benchmark leakage")
    if not contamination.get("passed_available_benchmarks"):
        failures.append("one or more available benchmark contamination gates failed")
    if contamination.get("missing_or_unimplemented_gates"):
        failures.append(
            "benchmark gates are missing or unimplemented: "
            + ", ".join(contamination["missing_or_unimplemented_gates"])
        )
    if not contamination.get("passed_all_requested_benchmarks"):
        failures.append("not every requested benchmark gate passed")
    if provenance.get("config_sha256") != config_sha:
        failures.append("provenance report does not fingerprint the config")
    if not provenance.get("passed") or provenance.get("failures"):
        failures.append("training-source provenance gate failed")

    expected_benchmarks = set(config.get("benchmarks", {}).get("target", []))
    indexed_benchmarks = {
        name
        for name, values in contamination.get("benchmarks", {}).items()
        if values.get("status") == "indexed"
    }
    if indexed_benchmarks != expected_benchmarks:
        failures.append(
            "indexed benchmark set differs from the configured target set: "
            f"indexed={sorted(indexed_benchmarks)}, expected={sorted(expected_benchmarks)}"
        )
    if failures:
        raise ValueError("formal VQA promotion blocked: " + "; ".join(failures))

    candidate_dir = candidate_manifest.parent
    if candidate_manifest.name != "manifest.json":
        raise ValueError("candidate manifest must be named manifest.json")
    output = Path(
        output_dir or Path(config["output_root"]) / "final_vqa"
    ).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    if output.parent != candidate_dir.parent:
        raise ValueError("candidate and final directory must share a parent for atomic promotion")

    canonical_contamination, contamination_sha = _stage_evidence(
        contamination_path, candidate_dir, "contamination_report.json"
    )
    canonical_provenance, provenance_sha = _stage_evidence(
        provenance_path, candidate_dir, "provenance_report.json"
    )

    gate = {
        "schema_version": 1,
        "contract": "formal_vqa_promotion_all_requested_gates_passed",
        "candidate_manifest_sha256": candidate_sha,
        "config": str(config_path),
        "config_sha256": config_sha,
        "contamination_report": str(output / canonical_contamination.name),
        "contamination_report_sha256": contamination_sha,
        "provenance_report": str(output / canonical_provenance.name),
        "provenance_report_sha256": provenance_sha,
        "benchmarks": sorted(indexed_benchmarks),
    }
    gate_path = candidate_dir / "formal_gate.json"
    if gate_path.exists():
        raise FileExistsError(gate_path)
    temporary = gate_path.with_name(f".{gate_path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, gate_path)
    os.replace(candidate_dir, output)
    gate["output"] = str(output)
    return gate
