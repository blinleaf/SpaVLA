from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from jsonschema import Draft202012Validator

from src import v4_run, v4_sources
from src.__main__ import main
from src.config import Layout
from src.v4_config import InputConfigError, load_input_config
from src.v4_delivery import build_delivery, delivery_path, write_delivery
from src.v4_rules import RulePlan
from src.v4_sources import EpisodeRef, preflight, resolve_source, successful_episode_ids


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "schemas/spatial_qa_delivery_v1.schema.json").read_text())


def dataset_config(tmp_path: Path, *, fractal_layout: str = "sharded"):
    filename = tmp_path / "datasets.yaml"
    filename.write_text(
        "version: 1\ndatasets:\n"
        "  bridge:\n    lerobot_root: bridge_rgb\n    scene_graph_root: bridge_graph\n"
        "  fractal:\n    lerobot_root: fractal_rgb\n    scene_graph_root: fractal_graph\n"
    )
    for dataset, idx, layout, camera in (
        ("bridge", 1, "flat", "image_0"),
        ("fractal", 1, fractal_layout, "image"),
    ):
        root = tmp_path / f"{dataset}_graph"
        if layout == "flat":
            annotation_dir, mask_dir = root / "annotations", root / "masks"
        else:
            annotation_dir = mask_dir = root / "shards" / dataset / "single" / "shard_000_ep000000_000999"
        annotation_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        (annotation_dir / f"episode_{idx:06d}_annotation.json").write_text("{}")
        (mask_dir / f"episode_{idx:06d}_hybrid_scene_graph_masks.npz").touch()
        if layout == "sharded":
            (annotation_dir / "run_manifest.json").write_text('{"successful": [1]}')
        video = tmp_path / f"{dataset}_rgb/videos/chunk-000/observation.images.{camera}/episode_{idx:06d}.mp4"
        video.parent.mkdir(parents=True)
        video.touch()
    return load_input_config(filename)


def test_yaml_routes_both_datasets_and_ignores_legacy_environment(tmp_path, monkeypatch):
    inputs = dataset_config(tmp_path)
    monkeypatch.setattr(v4_sources, "BRIDGE_ANNOTATION_ROOT", tmp_path / "wrong")
    monkeypatch.setattr(v4_sources, "FRACTAL_ANNOTATION_ROOT", tmp_path / "wrong")
    monkeypatch.setattr(v4_sources, "FRACTAL_MASK_ROOT", tmp_path / "wrong")
    monkeypatch.setenv("SPATIAL_QA_V4_BRIDGE_CAMERA", "wrong")
    before = v4_sources.BRIDGE_ANNOTATION_ROOT
    monkeypatch.chdir(tmp_path.parent)
    refs = [EpisodeRef("bridge", 1), EpisodeRef("fractal", 1)]
    assert preflight(refs, inputs=inputs) == []
    for ref in refs:
        assert successful_episode_ids(ref.dataset, inputs) == {1}
        paths = resolve_source(ref, inputs)
        assert paths.rgb_video.is_relative_to(tmp_path / f"{ref.dataset}_rgb")
        assert paths.annotation.is_relative_to(tmp_path / f"{ref.dataset}_graph")
        assert paths.camera == {"bridge": "image_0", "fractal": "image"}[ref.dataset]
    assert v4_sources.BRIDGE_ANNOTATION_ROOT == before


def test_fractal_flat_release_and_missing_files(tmp_path):
    inputs = dataset_config(tmp_path, fractal_layout="flat")
    ref = EpisodeRef("fractal", 1)
    paths = resolve_source(ref, inputs)
    assert paths.annotation.parent.name == "annotations"
    assert preflight([ref], inputs=inputs) == []
    paths.rgb_video.unlink()
    assert any("RGB video not found" in item for item in preflight([ref], inputs=inputs))


@pytest.mark.parametrize("contents", [
    "version: 2\ndatasets: {}",
    "version: 1\nversion: 1\ndatasets: {}",
    "version: 1\ndatasets: {droid: {}}",
    "version: 1\ndatasets: {bridge: {lerobot_root: x}}",
    "version: 1\ndatasets: {bridge: {lerobot_root: x, scene_graph_root: y, typo: z}}",
    "version: 1\ndatasets: {bridge: {lerobot_root: x, scene_graph_root: y, camera: '../x'}}",
    "version: 1\ndatasets: {bridge: {lerobot_root: x, scene_graph_root: y, scene_graph_layout: guess}}",
    "version: 1\ndatasets: {bridge: {lerobot_root: x, scene_graph_root: y}, bridge: {}}",
    "!!python/object/apply:os.system ['false']",
])
def test_invalid_yaml_is_rejected_before_api(tmp_path, contents):
    path = tmp_path / "bad.yaml"
    path.write_text(contents)
    with pytest.raises(InputConfigError):
        load_input_config(path)


def test_yaml_variable_expansion_and_no_fallback_for_unconfigured_dataset(tmp_path, monkeypatch):
    path = tmp_path / "single.yaml"
    path.write_text("version: 1\ndatasets:\n  bridge:\n    lerobot_root: ${TEST_RGB_ROOT}\n    scene_graph_root: graph\n")
    monkeypatch.delenv("TEST_RGB_ROOT", raising=False)
    with pytest.raises(InputConfigError, match="unset environment"):
        load_input_config(path)
    monkeypatch.setenv("TEST_RGB_ROOT", str(tmp_path / "rgb"))
    inputs = load_input_config(path)
    assert inputs.for_dataset("bridge").lerobot_root == tmp_path / "rgb"
    with pytest.raises(InputConfigError, match="not configured"):
        resolve_source(EpisodeRef("fractal", 1), inputs)


def test_ambiguous_layout_does_not_silently_select_release(tmp_path):
    inputs = dataset_config(tmp_path)
    graph = tmp_path / "fractal_graph"
    (graph / "annotations").mkdir()
    (graph / "masks").mkdir()
    with pytest.raises(InputConfigError, match="both flat and sharded"):
        resolve_source(EpisodeRef("fractal", 1), inputs)


def test_overlapping_shards_and_bad_manifest_are_reported(tmp_path):
    inputs = dataset_config(tmp_path)
    shard = resolve_source(EpisodeRef("fractal", 1), inputs).annotation.parent
    (shard / "run_manifest.json").write_text('{"successful": [1000]}')
    with pytest.raises(InputConfigError, match="outside its shard"):
        successful_episode_ids("fractal", inputs)
    (shard / "run_manifest.json").write_text('{"successful": [1]}')
    (shard.parent / "shard_001_ep000001_000999").mkdir()
    v4_sources._configured_shards.cache_clear()
    with pytest.raises(InputConfigError, match="exactly one shard range, found 2"):
        resolve_source(EpisodeRef("fractal", 1), inputs)


def pair():
    return {
        "slot_id": "2.2.dist.01", "task_family": "spatial_relation_qa",
        "category": "spatial_distance", "subtype": "object_distance",
        "question_format": "multiple_choice", "frame_refs": {"frames": [0]},
        "question_en": "[Frame 0] How far apart are the cup and bowl centers?",
        "answer_en": "D", "correct_option": "D",
        "options_en": ["A. about 17 cm", "B. about 27 cm", "C. about 37 cm", "D. about 7 cm"],
        "metric": {"kind": "center_to_center_distance", "value_cm": 7,
                   "interval_cm": [2.9, 10.9], "metric_verified": False, "quality": "approximate"},
        "resolved_instance_ids": ["unconfirmed_upstream_prior"],
        "question_zh": "审阅文本不进入英文交付",
    }


def record(inputs=None, *, dataset="bridge", status="partial"):
    ref = EpisodeRef(dataset, 1)
    result = {
        "dataset": dataset, "episode_idx": 1, "episode_key": ref.key,
        "status": status, "success": status in {"complete", "partial"},
        "delivery_status": "evidence_limited" if status == "partial" else None,
        "original_instruction": "Move the cup next to the bowl.",
        "validation_mode": "audit_only", "qa_pairs": [pair()] if status in {"complete", "partial"} else [],
        "reserve_pairs": [pair()], "refused_pairs": [{"slot_id": "2.1.rel.01"}],
        "planning_refusals": [],
        "keyframes": [{"purpose": "pre_action", "frame_idx": 0},
                      {"purpose": "midpoint_auxiliary", "frame_idx": 5},
                      {"purpose": "final", "frame_idx": 10}],
    }
    if inputs:
        result["source"] = resolve_source(ref, inputs).to_dict()
        result["input_config"] = inputs.for_record(dataset)
    if status == "ineligible":
        result["eligibility"] = {"reasons": ["scene_graph_not_successful"]}
    if status == "pipeline_error":
        result["error"] = {"type": "TimeoutError", "message": "test timeout"}
    return result


@pytest.mark.parametrize("status", ["complete", "partial", "ineligible", "pipeline_error", "dry_run"])
def test_all_episode_states_share_delivery_schema(tmp_path, status):
    inputs = dataset_config(tmp_path)
    raw = record(inputs, status=status)
    before = copy.deepcopy(raw)
    delivery = build_delivery(raw)
    Draft202012Validator.check_schema(SCHEMA)
    Draft202012Validator(SCHEMA).validate(delivery)
    assert raw == before
    assert delivery["source"]["lerobot"]["video"].startswith("videos/")
    assert delivery["source"]["scene_graph"]["annotation"].startswith("annotations/")
    assert delivery["source"]["scene_graph"]["layout"] == "flat"
    assert delivery["status"] == status
    assert delivery["success"] == raw["success"]
    assert delivery["provenance"]["acceptance_is_correctness_score"] is False


def test_delivery_preserves_qa_options_and_metric_without_semantic_checks():
    raw = record()
    original = raw["qa_pairs"][0]
    original["answer_en"] = "D. The answer is D."  # Do not enforce letter-only after GPT.
    delivery = build_delivery(raw)
    qa = delivery["qa_pairs"][0]
    assert qa["answer"] == original["answer_en"]
    assert qa["question"] == original["question_en"]
    assert [row["label"] for row in qa["options"]] == list("ABCD")
    assert [row["text"] for row in qa["options"]] == [row[3:] for row in original["options_en"]]
    assert qa["metric"]["value"] == 7 and qa["metric"]["unit"] == "cm"
    assert qa["metric"]["verified"] is False
    assert "resolved_instance_ids" not in qa and "question_zh" not in qa
    assert len(delivery["qa_pairs"]) == 1
    assert delivery["summary"]["reserve_count"] == 1
    assert delivery["summary"]["refused_count"] == 1


def test_resume_exports_without_another_model_call_and_preserves_audit(tmp_path):
    inputs = dataset_config(tmp_path)
    layout = Layout("test", tmp_path / "output").ensure()
    refs = [EpisodeRef("bridge", 1), EpisodeRef("fractal", 1)]
    audits = {}
    for ref in refs:
        raw = record(inputs, dataset=ref.dataset)
        path = layout.instructions / ref.dataset / "episode_000001_spatial_qa_v4.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(raw))
        audits[path] = path.read_bytes()
    # No fake client methods: an accidental new call would make this test fail.
    records, fresh = v4_run.run(refs, layout, client=object(), workers=2, inputs=inputs)
    assert len(records) == 2 and fresh == []
    for ref in refs:
        out = delivery_path(layout.root, ref.dataset, 1)
        Draft202012Validator(SCHEMA).validate(json.loads(out.read_text()))
    assert all(path.read_bytes() == data for path, data in audits.items())
    index = json.loads((layout.root / "annotations/index.json").read_text())
    assert all((layout.root / row["path"]).is_file() for row in index["episodes"])


def test_changed_yaml_source_is_not_reused(tmp_path):
    inputs = dataset_config(tmp_path)
    layout = Layout("test", tmp_path / "output").ensure()
    raw = record(inputs)
    raw["source"]["annotation"] = "/a/different/release.json"
    v4_run._write_episode_record(layout, raw)
    with pytest.raises(InputConfigError, match="source paths differ"):
        v4_run.run([EpisodeRef("bridge", 1)], layout, client=object(), workers=2, inputs=inputs)


def test_legacy_export_keeps_original_prompt_hash(tmp_path):
    raw = record()
    req = tmp_path / "pipeline/calls/bridge/episode_000001_spatial_qa_v4.request.json"
    req.parent.mkdir(parents=True)
    req.write_text(json.dumps({"prompt_sha256": "historical-hash", "model": "historical-model"}))
    result = write_delivery(tmp_path, raw)
    assert result["provenance"]["prompt_sha256"] == "historical-hash"
    assert result["provenance"]["model"] == "historical-model"


def test_cli_rejects_yaml_on_old_profile_and_bad_config_before_client(tmp_path, monkeypatch):
    def no_client(**kwargs):
        pytest.fail("configuration failure must precede model client construction")
    monkeypatch.setattr(v4_run, "LlmClient", no_client)
    with pytest.raises(SystemExit, match="only by --profile spatial-qa-v4"):
        main(["run", "--config", "missing.yaml"])
    with pytest.raises(SystemExit, match="input configuration failed"):
        main(["run", "--profile", "spatial-qa-v4", "--config", str(tmp_path / "missing.yaml")])


@pytest.mark.parametrize("outcome", ["success", "ineligible", "api_error"])
def test_yaml_run_calls_once_and_writes_both_formats(tmp_path, monkeypatch, outcome):
    inputs = dataset_config(tmp_path)
    ref = EpisodeRef("bridge", 1)
    layout = Layout("test", tmp_path / "output").ensure()
    closed = []
    monkeypatch.setattr(v4_run, "load_source", lambda r, cfg: (
        object(), SimpleNamespace(close=lambda: closed.append(True)), resolve_source(r, cfg)
    ))
    plan = RulePlan(ref, {"eligible": outcome != "ineligible", "reasons": []}, record()["keyframes"], [], [], {},
                    {"original_instruction": "Move the cup."})
    monkeypatch.setattr(v4_run, "build_rule_plan", lambda *args: plan)
    monkeypatch.setattr(v4_run, "render_user", lambda *args: "test input")
    def visual(episode, masks, paths, keyframes, out):
        from PIL import Image
        out.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(out / "paired_storyboard.jpg")
        return {"images": {"paired_storyboard.jpg": {"path": str(out / "paired_storyboard.jpg")}}}
    monkeypatch.setattr(v4_run, "build_storyboards", visual)
    def reconcile(*args, **kwargs):
        assert kwargs["strict_validation"] is False
        result = {key: [] for key in (
            "reserve_pairs", "rejected_pairs", "refused_pairs", "missing_slot_ids", "unknown_slot_ids",
            "duplicate_slot_ids", "episode_notes", "faults", "unnumbered_objects", "audit_findings",
        )}
        result.update(qa_pairs=[pair()], counts={"kept": 1, "delivered_operation": 0, "delivered_scene": 1},
                      object_inventory_complete=None, action_target_audit=None, validation_mode="audit_only")
        return result
    monkeypatch.setattr(v4_run, "reconcile_and_validate", reconcile)
    class FakeClient:
        provider = "test"
        model = "test-model"
        reasoning_effort = "low"
        calls = 0
        def complete_json_with_meta(self, **kwargs):
            self.calls += 1
            assert len(kwargs["content"]) == 2  # One image + one text, not one request/slot.
            if outcome == "api_error":
                raise RuntimeError("test gateway error")
            return {"pairs": []}, {"usage": {"total_tokens": 1}}
    client = FakeClient()
    result = v4_run._annotate_one(ref, layout, client=client, system="test system",
                                  max_completion_tokens=24576, inputs=inputs)
    expected_status = {"success": "partial", "ineligible": "ineligible", "api_error": "pipeline_error"}[outcome]
    assert result["status"] == expected_status
    assert client.calls == (0 if outcome == "ineligible" else 1)
    assert closed == [True]
    output = json.loads(delivery_path(layout.root, "bridge", 1).read_text())
    Draft202012Validator(SCHEMA).validate(output)
    if outcome == "success":
        assert output["qa_pairs"][0]["answer"] == "D"
        assert output["provenance"]["model"] == "test-model"
    else:
        assert output["qa_pairs"] == [] and output["success"] is False
        assert output["error"] is not None
    assert (layout.instructions / "bridge/episode_000001_spatial_qa_v4.json").is_file()
