"""New immutable pools for mapped DROID 5 Hz and Fractal SOL decision QA.

No raw video/action/annotation is rewritten. Bad QA is retained in quarantine;
episode identity/mapping errors fail publication instead of being guessed away.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import zipfile

import numpy as np
import pyarrow.parquet as pq

from scripts.data.prepare_robot_spatial_delivery import canonical_text, digest, normalize_qa, SCHEMA


CAMERAS = {"ext1_cam": "exterior_image_1_left", "ext2_cam": "exterior_image_2_left",
           "wrist_cam": "wrist_image_left"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_single_frame(question, frames):
    require(len(frames) == 1, "standalone QA must refer to one evidence time")
    mentioned = [int(v) for v in re.findall(r"\[Frame\s+(\d+)\]", question, re.I)]
    require(all(v == frames[0] for v in mentioned), "question_frame_conflicts_with_evidence")


def validate_decision(obj, qa):
    """Check source target audit and recompute geometric answer, not robot planning."""
    require(qa["taxonomy"]["subcategory"] == "action_decision", "not action_decision")
    require(obj["eligibility"].get("operated_object_verified") is True, "unverified operated object")
    require(obj["action_target_audit"]["status"] == "consistent", "inconsistent target audit")
    require(not qa.get("refused_reason") and qa.get("validation_disposition") == "audit_only_model_accepted",
            "QA not accepted by source")
    require(qa["question_format"] == "direct_answer" and not qa.get("options_en"), "unexpected options")
    frames = qa["frame_refs"]["frames"]
    validate_single_frame(qa["question_en"], frames)
    e, s = qa["evidence"], qa["semantic_contract"]
    require(frames == [e["frame_idx"]], "evidence frame mismatch")
    target_id = e["target"]["instance_id"]
    require(e.get("target_matches_upstream_selection") is True
            and target_id in e["upstream_selected_instance_ids"]
            and target_id in qa["resolved_instance_ids"], "target identity mismatch")
    delta = np.asarray(e["target"]["center_base_m"], dtype=float) - np.asarray(e["eef_position_base_m"], dtype=float)
    require(delta.shape == (3,) and np.isfinite(delta).all(), "invalid geometry")
    distance = float(np.linalg.norm(delta))
    require(abs(distance - e["eef_to_target_distance_m"]) < 3e-4, "distance evidence mismatch")
    if qa["subtype"] == "next_gripper_direction":
        require(np.allclose(delta, e["eef_to_target_delta_m"], atol=2e-4, rtol=0), "delta evidence mismatch")
        axis = int(np.argmax(np.abs(delta)))
        direction = (("behind", "front"), ("right", "left"), ("below", "above"))[axis][int(delta[axis] > 0)]
        require(s["answer_direction_code"] == direction, "direction answer disagrees with geometry")
        aliases = {"front": "front|forward|forwards", "behind": "behind|back|backward|backwards",
                   "above": "above|up|upward|upwards", "below": "below|down|downward|downwards",
                   "left": "left|leftward|leftwards", "right": "right|rightward|rightwards"}
        require(re.search(r"\b(?:" + aliases[direction] + r")\b", qa["answer_en"], re.I) is not None, "text direction mismatch")
    else:
        require(qa["subtype"] == "next_gripper_distance", "unknown decision subtype")
        cm = s["answer_distance_cm"]
        require(abs(cm - distance * 100) <= 0.52, "centimeter answer disagrees with geometry")
        require(re.search(rf"\b{cm}\s*(?:cm|centimetres?|centimeters?)\b", qa["answer_en"], re.I) is not None, "text distance mismatch")
    return {"delta_recomputed_m": delta.tolist(), "distance_recomputed_m": distance,
            "target_id": target_id, "target_matches_source_operated_object": True}


def video_path(info, episode, camera):
    return info["video_path"].format(episode_chunk=episode // info["chunks_size"],
        episode_index=episode, video_key="observation.images." + camera)


def prepare(*, kind, archive_path, dataset_root, output):
    root, output, archive_path = map(lambda p: Path(p).resolve(), (dataset_root, output, archive_path))
    stage = output.with_name(output.name + ".incomplete")
    require(not output.exists() and not stage.exists(), f"Refusing overwrite: {output}")
    info = json.loads((root / "meta/info.json").read_text())
    meta = {r["episode_index"]: r for r in map(json.loads, (root / "meta/episodes.jsonl").open())}
    train_start, train_end = map(int, info["splits"]["train"].split(":"))
    mapping = {}
    if kind == "droid":
        require(info["fps"] == 5, "DROID requires the explicit 5 Hz dataset")
        for m in map(json.loads, (root / "meta/source_episode_map.jsonl").open()):
            require(m["annotation_episode_index"] not in mapping, "duplicate annotation mapping")
            mapping[m["annotation_episode_index"]] = m
    before = archive_path.stat()
    archive_sha = digest(archive_path)
    counts, taxonomy, seen, rows, rejected = Counter(), Counter(), set(), [], []
    unmatched = []
    with zipfile.ZipFile(archive_path) as z:
        pattern = "/annotations/droid/" if kind == "droid" else "/instructions/fractal/"
        members = sorted(n for n in z.namelist() if pattern in n and n.endswith(".json"))
        require(members and len(members) == len(set(members)), "missing/duplicate delivery members")
        for k, member in enumerate(members):
            payload = z.read(member)
            obj = json.loads(payload)
            old_id = obj["episode_idx"]
            if kind == "droid" and old_id not in mapping:
                # Same number of episodes does not imply the same episode set.
                # Preserve these entire records, never guess a nearest/local ID.
                unmatched.append({"reason": "annotation_episode_missing_from_5hz_dataset", "member": member, "record": obj})
                continue
            episode = mapping[old_id]["episode_index"] if kind == "droid" else old_id
            require(type(episode) is int and train_start <= episode < train_end and episode not in seen,
                    f"invalid/non-train/duplicate episode: {episode}")
            seen.add(episode)
            expected_dataset = "droid" if kind == "droid" else "fractal"
            require(obj["dataset"] == expected_dataset and obj["episode_key"] == f"{expected_dataset}:{old_id}", "source identity mismatch")
            local = meta[episode]
            length = local["length"]
            require(canonical_text(obj["original_instruction"]) in {canonical_text(t) for t in local["tasks"]},
                    f"instruction/local episode mismatch: {episode}")
            source = {"delivery_archive": str(archive_path), "archive_sha256": archive_sha,
                "delivery_member": member, "sha256": hashlib.sha256(payload).hexdigest(),
                "episode_key": obj["episode_key"], "upstream": obj["source"]}
            row = {"schema_version": SCHEMA, "dataset": root.name, "episode_id": episode,
                "episode_length": length, "original_instruction": obj["original_instruction"],
                "qa_2_1": [], "qa_2_2": [], "source": source,
                "parquet": info["data_path"].format(episode_chunk=episode // info["chunks_size"], episode_index=episode)}
            require((root / row["parquet"]).is_file(), "missing parquet")
            if kind == "droid":
                require(obj["schema_version"] == "spatial_qa_delivery_v1" and obj["success"] is True, "bad DROID delivery")
                m, mv = mapping[old_id], obj["source"]["multiview"]
                fm, va = mv["frame_mapping"], mv["view_assignment"]
                for key, expected in {"mapping_validated": True, "subset_episode_index": old_id,
                        "source_episode_index": m["source_episode_index"], "source_fps": 15,
                        "annotation_fps": 5, "source_frame_stride": 3, "source_frame_phase": 0,
                        "drop_final_selected_frame": True, "annotation_length_frames": length,
                        "source_length_frames": m["source_length_15fps"],
                        "annotation_frame_indices": list(range(length)), "source_frame_indices": list(range(0, length * 3, 3))}.items():
                    require(fm[key] == expected, f"DROID mapping mismatch: {old_id}/{key}")
                require(m["length_5fps"] == length and length == len(range(0, m["source_length_15fps"], 3)) - 1,
                        "5 Hz terminal/length mismatch")
                require(local["annotation_episode_index"] == old_id and local["source_episode_index"] == m["source_episode_index"],
                        "local metadata ID mismatch")
                require(va["binding_status"] == "verified" and va["pair_status"] == "opposite_sides", "unverified camera sides")
                order = va["camera_order"]
                require(order == [va["left_view"], va["right_view"], va["wrist_view"]]
                        and set(order) == set(CAMERAS) and order[2] == "wrist_cam", "invalid camera order")
                for view, camera in CAMERAS.items():
                    require(mv["videos"][view]["camera"] == camera and va["views"][view]["image_key"] == camera,
                            "camera source binding mismatch")
                    require(mv["videos"][view]["rgb_video"] == video_path(info, m["source_episode_index"], camera),
                            "upstream video original ID mismatch")
                require(mv["primary_camera"] == order[0] and obj["source"]["lerobot"]["camera"] == CAMERAS[order[0]], "primary camera mismatch")
                row["runtime_camera_order"] = [CAMERAS[v] for v in order]
                row["videos"] = {c: video_path(info, episode, c) for c in row["runtime_camera_order"]}
                row["video"] = row["videos"][row["runtime_camera_order"][0]]
                row["frames"] = obj["frames"]
                require(row["frames"]["before"] == 0 and row["frames"]["after"] == length - 1, "keyframe mismatch")
                source["runtime_episode_mapping"] = m
                counts["left_" + order[0]] += 1
                table = pq.read_table(root / row["parquet"], columns=["episode_index", "frame_index", "timestamp",
                    "source_episode_index", "annotation_episode_index", "source_frame_index", "action"])
                require(len(table) == length, "parquet length mismatch")
                for key, expected in {"episode_index": episode, "source_episode_index": m["source_episode_index"],
                        "annotation_episode_index": old_id}.items():
                    require(np.all(table[key].to_numpy() == expected), f"parquet ID mismatch: {key}")
                require(np.array_equal(table["frame_index"].to_numpy(), np.arange(length)), "parquet frame mismatch")
                require(np.array_equal(table["source_frame_index"].to_numpy(), np.arange(length) * 3), "parquet source-frame mismatch")
                require(np.allclose(table["timestamp"].to_numpy(), np.arange(length) / 5, atol=1e-5, rtol=0), "5 Hz timestamp mismatch")
                actions = np.asarray(table["action"].to_pylist())
                require(actions.shape == (length, 7) and np.isfinite(actions).all(), "invalid action tensor")
                require(((actions[:, 6] >= 0) & (actions[:, 6] <= 1)).all(), "invalid gripper command")
                counts["validated_action_rows"] += length
            else:
                require(obj["schema_version"] == "spatial_qa_annotation_v4.6" and obj["success"] is True, "bad SOL delivery")
                row["runtime_camera_order"] = ["image"]
                row["video"] = video_path(info, episode, "image")
                row["videos"] = {"image": row["video"]}
                require(obj["source"]["rgb_video"].endswith("/" + row["video"]), "SOL video mismatch")
                require(obj["keyframes"][0]["frame_idx"] == 0 and obj["keyframes"][-1]["frame_idx"] == length - 1,
                        "SOL keyframe/episode length mismatch")
                row["frames"] = {"indexing": "zero_based", "before": 0, "midpoint_auxiliary": (length-1)//2, "after": length-1}
            require(all((root / p).is_file() for p in row["videos"].values()), "missing local camera video")
            qa_ids = set()
            for qa in obj["qa_pairs"]:
                qid = qa.get("id", qa.get("slot_id"))
                require(qid not in qa_ids, "duplicate QA ID")
                qa_ids.add(qid)
                taxonomy[f"{qid[:3]}/{qa['category']}/{qa['subtype']}"] += 1
                if kind != "droid" and not (qid.startswith("2.2.") and qa["category"] == "operation_state"):
                    continue
                try:
                    if kind == "droid":
                        require(qa["accepted"] is True, "not_accepted")
                        q = normalize_qa(qa, length)
                    else:
                        check = validate_decision(obj, qa)
                        q = normalize_qa({"id": qid, "task_family": qa["task_family"], "category": qa["category"],
                            "subtype": qa["subtype"], "format": qa["question_format"], "frame_indices": qa["frame_refs"]["frames"],
                            "question": qa["question_en"], "answer": qa["answer_en"], "options": [], "accepted": True,
                            "metric": qa.get("metric"), "source_raw_qa": qa, "decision_verification": check}, length)
                    if q["family"] == "2.2":
                        validate_single_frame(q["question"], q["frame_indices"])
                    row["qa_" + q["family"].replace(".", "_")].append(q)
                    counts[q["family"]] += 1
                    counts[q["subtype"]] += 1
                except (ValueError, KeyError, TypeError) as error:
                    rejected.append({"episode_id": episode, "annotation_episode_id": old_id, "source": source,
                                     "reason": str(error), "qa": qa})
            if kind == "droid" or row["qa_2_2"]:
                rows.append(row)
            if (k+1) % 500 == 0:
                print(f"[{kind}] {k+1}/{len(members)} episodes; QA={counts['2.1']+counts['2.2']}; quarantined={len(rejected)}", flush=True)
    if kind == "droid":
        require(set(meta) == {m["episode_index"] for m in mapping.values()}, "DROID metadata coverage mismatch")
    after = archive_path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), "archive changed during read")
    stage.mkdir(parents=True)
    files = {}
    for name, records in [("episodes", sorted(rows, key=lambda r:r["episode_id"])), ("rejected", rejected),
                          ("unmatched_annotations", unmatched),
                          ("unannotated_local_episodes", [meta[i] for i in sorted(set(meta)-seen)] if kind == "droid" else [])]:
        path = stage / f"{name}.jsonl"
        with path.open("x") as stream:
            for row in records:
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        files[name] = {"path": str(output / path.name), "sha256": digest(path)}
    report = {"schema_version": "robot_spatial_pool_manifest_v1", "source_dataset": kind,
        "dataset_root": str(root), "archive": str(archive_path), "archive_sha256": archive_sha,
        "source_episodes": len(seen), "retained_episodes": len(rows), "counts": dict(counts),
        "delivery_episode_files": len(members), "unmatched_annotation_episodes": len(unmatched),
        "unannotated_local_episodes": sorted(set(meta)-seen) if kind == "droid" else [],
        "source_taxonomy": dict(sorted(taxonomy.items())), "rejected_qa": len(rejected),
        "reject_reasons": dict(Counter(r["reason"] for r in rejected)), "files": files,
        "raw_media_action_mutation": "none", "source_split": "train",
        "qa22_policy": "one evidence time, all runtime camera views; CE-only; never action-expanded",
        "qa21_policy": "as existing Fractal: current action-window time; answer visible to action; evidence frames not input",
        "fractal_sol_scope": "delivered qa_pairs only; operation_state/action_decision; no reserve_pairs or invented QA",
        "limitations": "Source geometry/identity audit is not independent human verification or collision-free action planning."}
    (stage / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    os.replace(stage, output)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=["droid", "fractal_sol"], required=True)
    p.add_argument("--archive", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    result = prepare(kind=a.kind, archive_path=a.archive, dataset_root=a.dataset_root, output=a.output)
    print(json.dumps({k:result[k] for k in ("counts", "retained_episodes", "rejected_qa", "reject_reasons")}, indent=2))
