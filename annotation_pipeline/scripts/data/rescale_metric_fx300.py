#!/usr/bin/env python3
"""Rescale unverified Bridge/Fractal metric distances in a robot spatial QA pool.

The released Bridge/Fractal scene graphs used raw Depth Anything 3 output as meters.
DA3 metric depth is ``raw * focal / 300`` at the DA3 processing resolution (long side
504).  Following the convention fixed on 2026-10-26, the focal is the pipeline's table
fx at that resolution:

    bridge   478.01 / 300 = 1.5934   (legacy D435 fx 242.8 @ 256 -> 478.01 @ 504)
    fractal  366.41 / 300 = 1.2214   (fx 232.64 @ 320 -> 366.41 @ 504)

Camera extrinsics are a 2D (PnP) calibration, independent of depth.  Scaling depth by
k therefore moves every depth-derived point along its camera ray, so center-to-center
distances scale by exactly k and object-to-object directions are unchanged.  Only the
distance numbers are rewritten; no direction, relation, QA selection or count changes.

Scope: QAs whose ``metric.verified`` is false, i.e. scene-graph metric calibration
``native_unverified``.  Episodes the robot evidence corrected (``applied``) or verified
(``identity``) keep their values.  DROID (sensor depth) and the Fractal-sol action
decision QA are not inputs to this script.

Exact values come from the delivery ``instructions/*_spatial_qa_v4.json`` (unrounded
``value_m``), never from the rounded integer.  Single-choice ladders are rebuilt with
the generator's ``_numeric_options`` rule and seed, so they are what the generator
would have emitted for the corrected value.

Writes a new pool directory; the input pool is only read.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FX_PROC = {"bridge": 242.8 * 504 / 256, "fractal": 232.64 * 504 / 320}
FACTORS = {name: fx / 300.0 for name, fx in FX_PROC.items()}
CM_NUMBER = re.compile(r"\b(\d+(?:\.\d+)?)(\s*)cm\b")
TEXT_FIELDS = ("question", "answer", "training_question")
CHOICE_SUFFIX = "\nAnswer with the option letter only."
CHANGED_KEYS = {"question", "answer", "training_question", "options", "metric"}


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def key_slot(seed: str) -> int:
    return int(hashlib.sha256(seed.encode()).hexdigest(), 16) % 4


def numeric_ladder(
    value_cm: int,
    interval_cm: list[float],
    *,
    seed: str | None = None,
    rank: int | None = None,
    slot: int | None = None,
) -> tuple[list[int], str, int]:
    """``v4_rules._numeric_options``; with ``seed`` None, keep a given rank and slot."""
    value = max(1, int(value_cm))
    half = max(value - float(interval_cm[0]), float(interval_cm[1]) - value)
    step = max(5, int(math.ceil(2 * half + 1)))
    feasible_below = min(3, (value - 1) // step)
    if seed is not None:
        below = key_slot(f"{seed}|numeric-rank") % (feasible_below + 1)
        slot = key_slot(seed)
    else:
        below = min(int(rank), feasible_below)
    sorted_values = (
        [value - offset * step for offset in range(below, 0, -1)]
        + [value]
        + [value + offset * step for offset in range(1, 4 - below)]
    )
    rotation = (below - slot) % 4
    return sorted_values[rotation:] + sorted_values[:rotation], chr(65 + slot), below


def cm_numbers(text: str) -> list[int]:
    out = []
    for match in CM_NUMBER.finditer(text or ""):
        number = match.group(1)
        if "." in number:
            raise ValueError(f"non-integer cm value in text: {text!r}")
        out.append(int(number))
    return out


def replace_cm(text: str, mapping: dict[int, int]) -> str:
    def sub(match: re.Match[str]) -> str:
        old = int(match.group(1))
        if old not in mapping:
            raise KeyError(old)
        return f"{mapping[old]}{match.group(2)}cm"

    return CM_NUMBER.sub(sub, text)


def scaled_cm(value_m: float, k: float) -> int:
    return int(round(k * float(value_m) * 100.0))


def metric_dicts(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if "value_m" in node and "value_cm" in node and "interval_m" in node:
            found.append(node)
        for value in node.values():
            found.extend(metric_dicts(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(metric_dicts(value))
    return found


class DeliveryReader:
    """Reads the delivery annotation (for the sha256 check) and its instruction record."""

    def __init__(self) -> None:
        self._zips: dict[str, zipfile.ZipFile] = {}

    def _zip(self, path: str) -> zipfile.ZipFile:
        if path not in self._zips:
            self._zips[path] = zipfile.ZipFile(path)
        return self._zips[path]

    @staticmethod
    def _instruction_name(annotation_name: str) -> str:
        if "/annotations/" not in annotation_name or not annotation_name.endswith("_spatial_qa.json"):
            raise ValueError(f"unexpected delivery annotation path: {annotation_name}")
        return annotation_name.replace("/annotations/", "/instructions/").replace(
            "_spatial_qa.json", "_spatial_qa_v4.json"
        )

    def instruction_record(self, source: dict[str, Any]) -> dict[str, Any]:
        if "delivery_archive" in source:
            archive = self._zip(source["delivery_archive"])
            annotation = archive.read(source["delivery_member"])
            instruction = archive.read(self._instruction_name(source["delivery_member"]))
        elif "delivery_file" in source:
            annotation = Path(source["delivery_file"]).read_bytes()
            instruction = Path(self._instruction_name(source["delivery_file"])).read_bytes()
        else:
            raise ValueError(f"episode source has no delivery location: {sorted(source)}")
        if hashlib.sha256(annotation).hexdigest() != source["sha256"]:
            raise ValueError(f"delivery annotation sha256 mismatch for {source.get('episode_key')}")
        return json.loads(instruction)


def flatten(episode_lines: list[str], family: str) -> list[str]:
    out = []
    for line in episode_lines:
        record = json.loads(line)
        for qa in record[f"qa_{family.replace('.', '_')}"]:
            out.append(dumps({
                "episode_id": record["episode_id"],
                "original_instruction": record["original_instruction"],
                "qa": qa,
                "source": record["source"],
            }))
    return out


def jsonl_text(rows: list[str]) -> str:
    """An empty family is a zero-byte file, matching the pool writer."""
    return "\n".join(rows) + ("\n" if rows else "")


def rescale_episode(
    record: dict[str, Any],
    dataset: str,
    k: float,
    reader: DeliveryReader,
    stats: Counter,
    log: list[dict[str, Any]],
) -> dict[str, Any]:
    qas = [(family, qa) for family in ("qa_2_1", "qa_2_2") for qa in record[family]]
    unverified = [qa for _, qa in qas if qa.get("metric") and not qa["metric"]["verified"]]
    verified = [qa for _, qa in qas if qa.get("metric") and qa["metric"]["verified"]]
    if unverified and verified:
        raise ValueError(f"episode {record['episode_id']} mixes verified and unverified metrics")
    text_only = [
        qa for _, qa in qas
        if not qa.get("metric") and any(cm_numbers(qa.get(field)) for field in TEXT_FIELDS)
    ]
    if not unverified and not text_only:
        return record

    # Text-only numbers are rescaled only when the instruction record shows the episode
    # is unverified (checked per QA below).
    instruction = reader.instruction_record(record["source"])
    if int(instruction["episode_idx"]) != int(record["episode_id"]):
        raise ValueError(f"instruction record episode mismatch for {record['episode_id']}")
    slots = {qa["slot_id"]: qa for qa in instruction["qa_pairs"]}
    episode_metrics = metric_dicts(instruction["qa_pairs"])
    episode_verified = {bool(m.get("metric_verified")) for m in episode_metrics}
    if unverified and episode_verified != {False}:
        raise ValueError(f"episode {record['episode_id']} instruction metrics are not all unverified")

    # Episode-level map, used only for numbers that a QA carries without its own metric.
    episode_map: dict[int, set[int]] = {}
    for m in episode_metrics:
        episode_map.setdefault(int(m["value_cm"]), set()).add(scaled_cm(m["value_m"], k))

    out = copy.deepcopy(record)
    for family in ("qa_2_1", "qa_2_2"):
        for index, qa in enumerate(record[family]):
            metric = qa.get("metric")
            if metric and not metric["verified"]:
                out[family][index] = rescale_metric_qa(record, qa, slots, k, dataset, stats, log)
            elif not metric and any(cm_numbers(qa.get(field)) for field in TEXT_FIELDS):
                if episode_verified != {False}:
                    stats["text_only_number_left_verified_or_unknown"] += 1
                    continue
                numbers = {n for field in TEXT_FIELDS for n in cm_numbers(qa.get(field))}
                mapping = {}
                for number in numbers:
                    targets = episode_map.get(number, set())
                    if len(targets) != 1:
                        raise ValueError(
                            f"episode {record['episode_id']} {qa['id']}: cannot map text-only {number} cm"
                        )
                    mapping[number] = next(iter(targets))
                new = copy.deepcopy(qa)
                for field in TEXT_FIELDS:
                    if new.get(field):
                        new[field] = replace_cm(new[field], mapping)
                out[family][index] = new
                stats["text_only_number_rescaled"] += 1
                log.append({"episode_id": record["episode_id"], "qa_id": qa["id"], "kind": "text_only_number",
                            "mapping_cm": {str(a): b for a, b in mapping.items()}})
    return out


def rescale_metric_qa(
    record: dict[str, Any],
    qa: dict[str, Any],
    slots: dict[str, dict[str, Any]],
    k: float,
    dataset: str,
    stats: Counter,
    log: list[dict[str, Any]],
) -> dict[str, Any]:
    episode_id = record["episode_id"]
    slot = slots.get(qa["id"])
    if slot is None or not slot.get("metric"):
        raise ValueError(f"episode {episode_id} {qa['id']}: no instruction metric for slot")
    source_metric = slot["metric"]
    old = qa["metric"]
    if (
        int(source_metric["value_cm"]) != int(old["value"])
        or [float(v) for v in source_metric["interval_cm"]] != [float(v) for v in old["interval"]]
        or bool(source_metric["metric_verified"]) != bool(old["verified"])
        or source_metric["kind"] != old["kind"]
    ):
        raise ValueError(f"episode {episode_id} {qa['id']}: instruction metric does not match delivered metric")

    value_m = float(source_metric["value_m"])
    interval_m = [float(v) for v in source_metric["interval_m"]]
    new_value = scaled_cm(value_m, k)
    new_interval = [round(k * interval_m[0] * 100.0, 1), round(k * interval_m[1] * 100.0, 1)]

    # The QA's own metric owns its number; other evidence distances (e.g. a named
    # competitor's distance) map only numbers the own metric does not use.
    mapping: dict[int, set[int]] = {}
    for m in metric_dicts(slot.get("evidence") or {}):
        mapping.setdefault(int(m["value_cm"]), set()).add(scaled_cm(m["value_m"], k))
    if mapping.get(int(old["value"]), {new_value}) != {new_value}:
        stats["evidence_number_collides_with_own_metric"] += 1
    mapping[int(old["value"])] = {new_value}

    new = copy.deepcopy(qa)
    if qa.get("options"):
        if qa["subtype"] != "object_distance":
            raise ValueError(f"episode {episode_id} {qa['id']}: unexpected choice subtype {qa['subtype']}")
        old_numbers = [cm_numbers(o["text"]) for o in qa["options"]]
        if any(len(n) != 1 for n in old_numbers) or len(old_numbers) != 4:
            raise ValueError(f"episode {episode_id} {qa['id']}: unexpected option texts")
        old_values = [n[0] for n in old_numbers]
        expected_tq = qa["question"] + "\n" + "\n".join(
            f"{o['label']}. {o['text']}" for o in qa["options"]
        ) + CHOICE_SUFFIX
        if qa["training_question"] != expected_tq:
            raise ValueError(f"episode {episode_id} {qa['id']}: unexpected choice training_question")
        frames = (slot.get("frame_refs") or {}).get("frames") or []
        seed = (
            f"{episode_id}|object_distance|{slot['resolved_instance_ids'][0]}"
            f"|{slot['landmark_instance_ids'][0]}|{frames[0]}"
        )
        reproduced, letter, _ = numeric_ladder(old["value"], old["interval"], seed=seed)
        if reproduced == old_values and letter == qa["answer"]:
            values, new_letter, below = numeric_ladder(new_value, new_interval, seed=seed)
            stats["choice_rebuilt_with_generator_seed"] += 1
        else:
            slot_index = ord(qa["answer"]) - 65
            rank = sorted(old_values).index(old_values[slot_index])
            values, new_letter, below = numeric_ladder(new_value, new_interval, rank=rank, slot=slot_index)
            stats["choice_rebuilt_keeping_rank"] += 1
            log.append({"episode_id": episode_id, "qa_id": qa["id"], "kind": "seed_not_reproduced"})
        if new_letter != qa["answer"]:
            raise ValueError(f"episode {episode_id} {qa['id']}: answer letter changed")
        old_rank = sorted(old_values).index(old_values[ord(qa["answer"]) - 65])
        if below != old_rank:
            stats["choice_true_value_rank_changed"] += 1
        new["options"] = [
            {**option, "text": f"about {number} cm"} for option, number in zip(qa["options"], values)
        ]
        if cm_numbers(qa["question"]):
            raise ValueError(f"episode {episode_id} {qa['id']}: number in choice question")
        new["training_question"] = new["question"] + "\n" + "\n".join(
            f"{o['label']}. {o['text']}" for o in new["options"]
        ) + CHOICE_SUFFIX
    else:
        numbers = {n for field in TEXT_FIELDS for n in cm_numbers(qa.get(field))}
        if int(old["value"]) not in numbers:
            raise ValueError(f"episode {episode_id} {qa['id']}: metric value absent from text")
        text_map = {}
        for number in numbers:
            targets = mapping.get(number, set())
            if len(targets) != 1:
                raise ValueError(f"episode {episode_id} {qa['id']}: ambiguous or unknown {number} cm in text")
            text_map[number] = next(iter(targets))
        if len(numbers) > 1:
            stats["text_with_additional_evidence_number"] += 1
            log.append({"episode_id": episode_id, "qa_id": qa["id"], "kind": "additional_evidence_number",
                        "mapping_cm": {str(a): b for a, b in text_map.items()}})
        for field in TEXT_FIELDS:
            if new.get(field):
                new[field] = replace_cm(new[field], text_map)

    new_metric = dict(old)
    new_metric["value"] = new_value
    new_metric["interval"] = new_interval
    new_metric["scale_correction"] = {
        "method": "da3_metric_depth_focal_over_300",
        "focal": "table_fx_at_da3_processing_resolution",
        "focal_px": round(FX_PROC[dataset], 2),
        "factor": round(k, 6),
        "original_value": old["value"],
        "original_interval": old["interval"],
    }
    new["metric"] = new_metric
    stats[f"rescaled/{qa['family']}/{qa['subtype']}"] += 1
    stats["rescaled_total"] += 1
    if old["kind"] == "verified_destination_to_landmark_distance" and new_value > 50:
        stats["destination_over_former_50cm_cap_kept"] += 1
    return new


def validate(
    old_lines: list[str], new_lines: list[str], k: float
) -> Counter:
    checks: Counter = Counter()
    if len(old_lines) != len(new_lines):
        raise AssertionError("episode count changed")
    mask = re.compile(r"\d+")
    for old_line, new_line in zip(old_lines, new_lines):
        old, new = json.loads(old_line), json.loads(new_line)
        if {key: v for key, v in old.items() if not key.startswith("qa_")} != {
            key: v for key, v in new.items() if not key.startswith("qa_")
        }:
            raise AssertionError(f"episode {old['episode_id']} metadata changed")
        for family in ("qa_2_1", "qa_2_2"):
            if [q["id"] for q in old[family]] != [q["id"] for q in new[family]]:
                raise AssertionError(f"episode {old['episode_id']} QA ids/order changed")
            for a, b in zip(old[family], new[family]):
                if a == b:
                    checks["qa_unchanged"] += 1
                    if a.get("metric") and not a["metric"]["verified"]:
                        raise AssertionError(f"{old['episode_id']} {a['id']}: unverified metric not rescaled")
                    continue
                if {key: v for key, v in a.items() if key not in CHANGED_KEYS} != {
                    key: v for key, v in b.items() if key not in CHANGED_KEYS
                }:
                    raise AssertionError(f"{old['episode_id']} {a['id']}: non-distance field changed")
                for field in TEXT_FIELDS:
                    if mask.sub("#", a.get(field) or "") != mask.sub("#", b.get(field) or ""):
                        raise AssertionError(f"{old['episode_id']} {a['id']}: {field} changed beyond digits")
                if a.get("metric") is None:
                    if b.get("metric") is not None or a.get("options") != b.get("options"):
                        raise AssertionError(f"{old['episode_id']} {a['id']}: text-only QA changed structure")
                    checks["qa_text_only_number_changed"] += 1
                    continue
                if a["metric"]["verified"]:
                    raise AssertionError(f"{old['episode_id']} {a['id']}: verified metric changed")
                bm = b["metric"]
                sc = bm["scale_correction"]
                if sc["original_value"] != a["metric"]["value"] or sc["original_interval"] != a["metric"]["interval"]:
                    raise AssertionError(f"{old['episode_id']} {a['id']}: original values not preserved")
                if abs(sc["factor"] - round(k, 6)) > 1e-12:
                    raise AssertionError("factor mismatch")
                if {key: v for key, v in a["metric"].items() if key not in {"value", "interval"}} != {
                    key: v for key, v in bm.items() if key not in {"value", "interval", "scale_correction"}
                }:
                    raise AssertionError(f"{old['episode_id']} {a['id']}: other metric fields changed")
                if a.get("options"):
                    nums = [cm_numbers(o["text"])[0] for o in b["options"]]
                    if b["answer"] != a["answer"] or nums[ord(b["answer"]) - 65] != max(1, bm["value"]):
                        raise AssertionError(f"{old['episode_id']} {a['id']}: answer option inconsistent")
                    if len(set(nums)) != 4:
                        raise AssertionError(f"{old['episode_id']} {a['id']}: duplicate options")
                    if [o["label"] for o in a["options"]] != [o["label"] for o in b["options"]]:
                        raise AssertionError(f"{old['episode_id']} {a['id']}: option labels changed")
                    checks["choice_checked"] += 1
                else:
                    text_numbers = {n for field in TEXT_FIELDS for n in cm_numbers(b.get(field))}
                    if bm["value"] not in text_numbers:
                        raise AssertionError(f"{old['episode_id']} {a['id']}: new value absent from text")
                    checks["direct_checked"] += 1
                lo, hi = bm["interval"]
                if not (lo <= bm["value"] + 0.5 and bm["value"] - 0.5 <= hi):
                    raise AssertionError(f"{old['episode_id']} {a['id']}: value outside interval")
                checks["qa_rescaled"] += 1
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, choices=sorted(FACTORS))
    parser.add_argument("--input", required=True, type=Path, help="robot spatial pool directory")
    parser.add_argument("--output", required=True, type=Path, help="new pool directory (must not exist)")
    args = parser.parse_args()

    k = FACTORS[args.dataset]
    src, dst = args.input, args.output
    if dst.exists():
        parser.error(f"output exists: {dst}")
    manifest = json.loads((src / "manifest.json").read_text())
    if "metric_rescale" in manifest:
        parser.error("pool already calibrated, use the raw normalized pool")
    for key in ("episodes", "2.1", "2.2"):
        if sha256_file(Path(manifest["files"][key]["path"])) != manifest["files"][key]["sha256"]:
            raise SystemExit(f"input {key} sha256 does not match its manifest")

    old_lines = (src / "episodes.jsonl").read_text().splitlines()
    for family, key in (("2.1", "2.1"), ("2.2", "2.2")):
        rebuilt = jsonl_text(flatten(old_lines, family))
        if hashlib.sha256(rebuilt.encode()).hexdigest() != manifest["files"][key]["sha256"]:
            raise SystemExit(f"flattening the input episodes does not reproduce qa_{family}")
    if any(dumps(json.loads(line)) != line for line in old_lines[:2000]):
        raise SystemExit("input serialization differs from compact ensure_ascii=False JSON")

    reader = DeliveryReader()
    stats: Counter = Counter()
    log: list[dict[str, Any]] = []
    new_lines = []
    for number, line in enumerate(old_lines, 1):
        record = json.loads(line)
        new_lines.append(dumps(rescale_episode(record, args.dataset, k, reader, stats, log)))
        if number % 2000 == 0:
            print(f"{args.dataset}: {number}/{len(old_lines)} episodes, rescaled {stats['rescaled_total']}", flush=True)

    checks = validate(old_lines, new_lines, k)

    dst.mkdir(parents=True)
    episodes_text = jsonl_text(new_lines)
    (dst / "episodes.jsonl").write_text(episodes_text)
    for family in ("2.1", "2.2"):
        (dst / f"qa_{family.replace('.', '_')}.jsonl").write_text(jsonl_text(flatten(new_lines, family)))
    (dst / "rejected.jsonl").write_bytes((src / "rejected.jsonl").read_bytes())

    new_manifest = copy.deepcopy(manifest)
    for key, name in (("episodes", "episodes.jsonl"), ("2.1", "qa_2_1.jsonl"), ("2.2", "qa_2_2.jsonl"),
                      ("rejected", "rejected.jsonl")):
        path = dst / name
        new_manifest["files"][key] = {"path": str(path), "sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    new_manifest["metric_rescale"] = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": str(Path(__file__).resolve()),
        "input_pool": str(src),
        "input_files": {key: manifest["files"][key] for key in ("episodes", "2.1", "2.2")},
        "method": "DA3 metric depth = raw * focal / 300; focal = table fx at DA3 processing resolution",
        "focal_px": round(FX_PROC[args.dataset], 2),
        "factor": round(k, 6),
        "scope": "QA metric.verified == false (scene-graph metric calibration native_unverified); "
                 "applied/identity episodes, directions, relations and QA selection unchanged",
        "value_source": "delivery instructions/*_spatial_qa_v4.json value_m / interval_m",
        "choice_rule": "v4_rules._numeric_options with the generator seed",
        "counts": dict(sorted(stats.items())),
        "validation": dict(sorted(checks.items())),
    }
    (dst / "manifest.json").write_text(json.dumps(new_manifest, ensure_ascii=False, indent=1) + "\n")
    (dst / "metric_rescale_log.jsonl").write_text("".join(dumps(row) + "\n" for row in log))

    for family in ("2.1", "2.2"):
        lines = (dst / f"qa_{family.replace('.', '_')}.jsonl").read_text().splitlines()
        if len(lines) != manifest["counts"][family]:
            raise SystemExit(f"qa_{family} count changed")
    print(json.dumps(new_manifest["metric_rescale"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
