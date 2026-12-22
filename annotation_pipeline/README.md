# ManiSpatial · Spatial QA and LeRobot export

[Home](../README.md) · [Tutorial](../TUTORIAL.md) · English · [简体中文](README.zh-CN.md)

[Plan locally](#plan) · [Generate or replay](#answer) · [Normalize](#pool) · [Other robots](#robots) · [Export](#export) · [Tests](#tests)

Already have [ManiSpatial-565K](https://huggingface.co/datasets/binwang02/ManiSpatial-565K)? Go to [model training](../model/README.md#training). To build new annotations, use the original video, motion, masks and 3D relations to propose spatial questions. Family 2.1 reformulates a manipulation instruction. Family 2.2 asks about the scene. These numbers describe question families, independently of LeRobot v2.1 or v3.0.

<a id="plan"></a>
## 1. Preview an episode locally

Prepare [the shared paths](../TUTORIAL.md#paths) and use the same `WORK` and `BRIDGE_ROOT` as the [graph build](../scene_graph_pipeline/README.md#build). Planning uses Linux, FFmpeg and Python 3.11. Export to LeRobot v3.0 also requires Python 3.12. Create this environment once from the repository root. On subsequent runs skip environment creation and installation.

```bash
source ./paths.local.sh
cd "$SPAVLA_ROOT/annotation_pipeline"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For graphs built with `bash run.sh graph`, substitute the directory printed by the launcher below. Skip this step after a manual build.

```bash
export GRAPH_RUN="/path/to/graph-XXXXXXXX"
```

A flat input has `annotations/` and `masks/` side by side. Import a raw output directory or ZIP to create it. With `--all` the importer lists explicit rejections missing a mask in `index.json`. A duplicate ID or a successful episode with a missing mask stops the import. A paired record can still be rejected. Choose a successful original ID from `checked.json`.

```bash
python pipeline.py import-graphs "${GRAPH_RUN:-$WORK}/raw/bridge" "$WORK/graphs/bridge" --all
cat "$WORK/graphs/bridge/index.json"
python pipeline.py plan --config configs/datasets.yaml --episodes bridge:1 \
  --output "$WORK" --tag demo
```

[The Bridge config](configs/datasets.yaml) expands `BRIDGE_ROOT` and `WORK`. The local planner makes zero model calls. Inspect `$WORK/plan/demo/visual/`, `pipeline/plans/` and `pipeline/calls/` under that run. If there are no candidates, check the target and graph evidence before requesting answers.

<a id="answer"></a>
## 2. Choose one response source

### A. Generate new answers

Only this path sends prompts and storyboard images to your configured endpoint. Set `SPATIAL_QA_API_BASE_URL`, `SPATIAL_QA_MODEL` and `SPATIAL_QA_API_KEY` in the environment. Use a multimodal Chat Completions endpoint that supports JSON objects, `max_completion_tokens` and the configured reasoning effort. Keep keys out of configs and archives.

```bash
python pipeline.py annotate --config configs/datasets.yaml --episodes bridge:1 \
  --output "$WORK" --tag demo --workers 1
python pipeline.py pack bridge "$WORK/annotate/demo" "$WORK/bridge.zip"
```

To process a batch, replace `--episodes bridge:1` with `--episodes-file refs.txt` and list one episode per line, such as `bridge:1`. Reuse a tag to resume a run. Choose a new tag when changing the inputs or model. Use `--strict-validation` to keep only results that pass semantic checks.

### B. Replay a saved reply offline

Set `CALL` to a saved JSON file containing `reply`. Replay rebuilds the input, checks the dataset, episode and ordered candidate IDs, and reports any prompt changes. Use a new output path for `bridge.zip`.

```bash
export CALL=/path/to/episode_000001_spatial_qa_v4.json
python qa/replay.py --config configs/datasets.yaml --call "$CALL" --output "$WORK/replayed"
python pipeline.py pack bridge "$WORK/replayed" "$WORK/bridge.zip"
```

Both paths produce a ZIP with `delivery/annotations/bridge/episode_000001_spatial_qa.json` and `delivery/instructions/bridge/episode_000001_spatial_qa_v4.json` for the example. Keep the full records for unrounded distances. See the [delivery schema](qa/schemas/spatial_qa_delivery_v1.schema.json).
<a id="pool"></a>
## 3. Build a normalized annotation pool

Use a fresh output path. For Bridge or Fractal supply one or more ZIPs after `--archive`. Choose the distance mode from how the input geometry was produced. The importer matches tasks, source paths, cameras, frame indices and episode lengths.

| Input geometry | Mode | Result |
| --- | --- | --- |
| Raw DA3 distances for Bridge or Fractal | `raw-da3` | Update distance questions, options and answers from the original measurements. Preserve a copy of the input pool. |
| Already calibrated metric distances | `calibrated` | Preserves submitted values. |

For Bridge and Fractal, `raw-da3` applies the camera focal-length correction once to distances marked `metric.verified = false`. It preserves verified measurements and robot actions. Check the intrinsics when switching cameras.

```bash
python pipeline.py pool bridge --root "$BRIDGE_ROOT" --archive "$WORK/bridge.zip" \
  --distance-mode raw-da3 --output "$WORK/pools/bridge"
```

<a id="robots"></a>
## 4. Optional Fractal and DROID inputs

For Bridge only, continue to [export](#export). Use [three_datasets.yaml](configs/three_datasets.yaml) for multi-dataset planning and [three_sources.json](configs/three_sources.json) for export. Make local copies and remove unused entries. Set all paths in the active environment.

| Input | Variables and assumptions |
| --- | --- |
| Fractal | `FRACTAL_ROOT`, `$WORK/graphs/fractal` and camera `observation.images.image` |
| DROID planning | `DROID_15HZ` with all three original streams, `DROID_GRAPHS`, `DROID_MAP` and `DROID_SIDES` with verified left/right bindings |
| DROID normalization | `DROID_5HZ` contains `meta/source_episode_map.jsonl`. Check the 3-to-1 frame mapping and review quarantined source IDs. |

```bash
python pipeline.py pool fractal --root "$FRACTAL_ROOT" --archive "$WORK"/fractal-parts/*.zip \
  --distance-mode raw-da3 --output "$WORK/pools/fractal"
python pipeline.py pool droid --root "$DROID_5HZ" --archive "$WORK/droid.zip" \
  --output "$WORK/pools/droid"
```

**Optional Fractal questions.** The standard [three-source configuration](configs/three_sources.json) uses the three spatial QA pools. The 565,305-question collection also includes 5,687 action-decision questions for Fractal. If you already have the corresponding annotation archive, use the command below and select [three_sources_with_actions.json](configs/three_sources_with_actions.json) for export and validation.

```bash
python pipeline.py pool fractal_sol --root "$FRACTAL_ROOT" --archive "$WORK/fractal-sol.zip" \
  --output "$WORK/pools/fractal_sol"
```

<a id="export"></a>
## 5. Export and validate both LeRobot layouts

Run inside `annotation_pipeline/` with the annotation environment active. Install the two loaders in separate environments. The wrapper invokes their absolute Python paths. [sources.json](configs/sources.json) pairs `BRIDGE_ROOT` with `$WORK/pools/bridge`. Relative paths in a config resolve from its own directory. Source actions and states must already follow the training convention.

```bash
python3.11 -m venv .venv21
python3.12 -m venv .venv30
export PY21="$PWD/.venv21/bin/python"
export PY30="$PWD/.venv30/bin/python"
"$PY21" -m pip install -r export/requirements-v21.txt
"$PY30" -m pip install -r export/requirements-v30.txt
python pipeline.py export --sources configs/sources.json \
  --output "$WORK/release" --workers 4 --limit 3
cat "$WORK/release/VALIDATED"
```

This example exports up to three episodes per robot. To export all episodes, remove `--limit 3` and choose a new directory. For the complete collection including the Fractal action-decision questions, use `--sources configs/three_sources_with_actions.json --expected-qa 565305`.

The exporter builds v2.1, converts it to v3.0 and checks both versions with their respective loaders. It compares the two exports before writing `VALIDATED`. The `build/` directory holds local source paths and validation reports. Use `v3.0/` or `v2.1/` for [training](../model/README.md#training).

To compare a three-source export against its annotations, pass the same configuration used for export. This example uses the standard spatial QA pools.

```bash
python export/check_annotations.py --sources configs/three_sources.json \
  --release "$WORK/full-release/v3.0"
```

<a id="tests"></a>
## 6. Run local tests

```bash
python -m pip install pytest
python -m pytest -q tests
(cd qa && python -m pytest -q tests)
```

Integration cases skip when assets are absent. To enable them, set `SPATIAL_QA_V4_BRIDGE_RELEASE` and `SPATIAL_QA_V4_FRACTAL_RELEASE` to complete flat graph directories. Point `SPATIAL_QA_V4_BRIDGE_VIDEO_ROOT` and `SPATIAL_QA_V4_FRACTAL_VIDEO_ROOT` at the respective `videos/` directories.
