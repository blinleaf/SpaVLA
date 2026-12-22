import json
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from pipeline import pack
from scripts.import_graphs import materialize


def test_complete_and_rejected(tmp_path):
    src = tmp_path / "archive.zip"
    out = tmp_path / "graphs"
    with ZipFile(src, "w") as z:
        z.writestr("root/annotations/episode_000001_annotation.json", '{"success":true}')
        z.writestr("root/masks/episode_000001_hybrid_scene_graph_masks.npz", b"sample")
        z.writestr("root/annotations/episode_000002_annotation.json", '{"success":false}')
        z.writestr("../unexpected", b"sample")
    materialize(src, out)
    report = json.loads((out / "index.json").read_text())
    assert report["episode_ids"] == [1] and report["rejected"] == [2]
    assert not (tmp_path / "unexpected").exists()
    with pytest.raises(FileExistsError):
        materialize(src, out)
    with pytest.raises(ValueError):
        materialize(src, tmp_path / "new", [2])
    assert not (tmp_path / "new").exists()


def test_missing_or_duplicate(tmp_path):
    src = tmp_path / "input"
    src.mkdir()
    path = "episode_000001_annotation.json"
    (src / path).write_text('{"success":true}')
    with pytest.raises(ValueError, match="Missing"):
        materialize(src, tmp_path / "out")
    (src / "shard").mkdir()
    (src / "shard" / path).write_text("{}")
    with pytest.raises(ValueError, match="Ambiguous"):
        materialize(src, tmp_path / "out")


def test_archive_preserves_raw_record(tmp_path):
    out = tmp_path / "delivery.zip"
    name = "episode_000001_spatial_qa"
    obj = {"episode_idx": 1, "episode_key": "bridge:1", "success": True}
    for kind, suffix in [("annotations", ""), ("instructions", "_v4")]:
        folder = tmp_path / kind / "bridge"
        folder.mkdir(parents=True)
        (folder / f"{name}{suffix}.json").write_text(json.dumps(obj))
    pack(tmp_path, out, "bridge")
    with ZipFile(out) as archive:
        assert len(archive.namelist()) == 2
        assert json.loads(archive.read(f"delivery/instructions/bridge/{name}_v4.json")) == obj


def test_reject_double_correction(tmp_path):
    (tmp_path / "manifest.json").write_text('{"metric_rescale":{}}')
    cmd = [sys.executable, "-m", "scripts.data.rescale_metric_fx300", "--dataset", "bridge",
           "--input", str(tmp_path), "--output", str(tmp_path / "out")]
    result = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode != 0 and "already calibrated" in result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("present,empty", [("2_1", "2_2"), ("2_2", "2_1")])
def test_single_family_jsonl(present, empty):
    from scripts.data.rescale_metric_fx300 import flatten, jsonl_text

    lines = [json.dumps(dict(episode_id=1, original_instruction="move the cube", source={},
                             **{"qa_" + present: [{"id": "sample"}], "qa_" + empty: []}))]
    assert jsonl_text(flatten(lines, empty.replace("_", "."))) == ""
    data = jsonl_text(flatten(lines, present.replace("_", ".")))
    assert data.endswith("\n") and json.loads(data)["qa"]["id"] == "sample"
