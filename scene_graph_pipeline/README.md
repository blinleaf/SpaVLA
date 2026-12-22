# ManiSpatial · Scene graphs

[Home](../README.md) · [Tutorial](../TUTORIAL.md) · English · [简体中文](README.zh-CN.md)

[Inspect](#inspect) · [Weights and services](#services) · [Build](#build) · [Read outputs](#quality) · [Other robots](#robots) · [Tests](#tests)

A scene graph tracks objects, gripper interactions and changes in distance over a demonstration. Try the included object inventory on the first Bridge demonstration in ManiSpatial-565K, or supply your own recordings and object names.

<a id="quick"></a>
## Build a graph for Bridge episode 1

Download the Bridge split of [ManiSpatial-565K v3.0](../TUTORIAL.md#downloads). The default launcher extracts source episode 1 from this split on first use. Complete the [environment setup](#inspect), [weight downloads](#services) and [GPU dependencies](patches/README.md) once. Use the [included inventory](examples/bridge.json) for episode 1. Run from the repository root.

```bash
bash run.sh graph
```

The launcher checks the input, starts five services, builds the graph, reopens both output files and stops its services. In the printed directory, look for `raw/bridge/` and `checked.json`. For episode 1, expect `success` to be true and `frames_with_masks` to be 45. See [quality checks](#quality) before using distances.

The steps below cover new recordings and manual control of the services.

<a id="inspect"></a>
## 1. Read the source on CPU

Follow [path setup](../TUTORIAL.md#paths). Use Linux, Python 3.11 and FFmpeg. In the repository root, create a separate environment once. The inspection step needs neither a GPU service nor a model endpoint.

```bash
source ./paths.local.sh
cd "$SPAVLA_ROOT/scene_graph_pipeline"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
if [ "$BRIDGE_ROOT" = "$WORK/bridge-example" ] && [ ! -e "$BRIDGE_ROOT" ]; then
  python examples/prepare_bridge.py "$MANI/ManiSpatial-565K-bridge" "$BRIDGE_ROOT"
fi
ls "$BRIDGE_ROOT"/meta/{info.json,episodes.jsonl,tasks.jsonl}
python scene_graph.py inspect bridge --root "$BRIDGE_ROOT" --episodes "$EPISODES"
```

The example copies the first 45 video frames without re-encoding and keeps the source episode ID, actions, states and timestamps. For your own data, set `BRIDGE_ROOT` to a directory with `meta/`, one Parquet file per episode under `data/` and one video per camera and episode under `videos/`. The reader checks frame order, image dimensions, states, actions and episode length.

### Prepare the object inventory

For other recordings, edit `EPISODES` and `OBJECTS` in `paths.local.sh`. For a generated inventory, set `export OBJECTS="$WORK/inventory/object_list.json"` in that file. From `scene_graph_pipeline/`, run `source ../paths.local.sh` after editing.

If you already have a reviewed JSON inventory, set `OBJECTS` in `paths.local.sh` and skip template generation. Otherwise, generate an editable inventory and up to five sampled frames per episode.

```bash
python inventory.py bridge --root "$BRIDGE_ROOT" --episodes "$EPISODES" \
  --output "$WORK/inventory"
```

**Edit `$WORK/inventory/object_list.json` before continuing.** The offline template starts empty. Check each episode's frames and prompt, retain the original ID, name the support surface, and use a short English noun phrase for each visible object. Use the same spelling in `interaction_object` and `objects`. Keep the other episodes and metadata when editing.

```json
{
  "episode_000001": {
    "objects": ["blue cube", "red hexagonal cup", "white cylindrical block", "rectangular block", "wooden table"],
    "surface_description": "wooden table",
    "interaction_object": "blue cube",
    "interaction_object_matched": true
  }
}
```

```bash
python scene_graph.py inspect bridge --root "$BRIDGE_ROOT" \
  --episodes "$EPISODES" --objects "$OBJECTS"
```

Check that the printed target matches the demonstration. The optional `inventory.py --online` route sends the sampled images and instruction to a vision endpoint using `OBJECT_API_BASE_URL`, `OBJECT_MODEL` and `OBJECT_API_KEY`. Choose a new output path for that run. Review the generated names before use.

<a id="services"></a>
## 2. Download weights and start the services

Place the files under `$WEIGHTS` exactly as listed. For the first two models keep the original configuration and tokenizer files alongside the weights. Follow the model host's access instructions for SAM 3.1.

| Download | Path under `$WEIGHTS` | Python override |
| --- | --- | --- |
| [Depth Anything 3 Metric](https://huggingface.co/depth-anything/DA3METRIC-LARGE/tree/main) | `DA3METRIC-LARGE/` | `DA3_PYTHON` |
| [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base/tree/main) | `grounding-dino-base/` | `GROUNDING_PYTHON` |
| [CoTracker3 Offline](https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth) | `scaled_offline.pth` | `COTRACKER_PYTHON` |
| [SAM 2.1 Hiera Large](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) | `sam2.1_hiera_large.pt` | `SAM2_PYTHON` |
| [SAM 3.1 Multiplex](https://huggingface.co/facebook/sam3.1/tree/main) | `sam3.1_multiplex.pt` | `SAM3_PYTHON` |

**Before starting**, install the [pinned GPU dependencies and both patches](patches/README.md) once. Use one visible GPU. Check that ports 5050, 5051 and 5053 and the service socket paths are free. The two SAM services use local Unix sockets. Each interpreter override accepts an absolute executable path and defaults to the current Python.

### Terminal A · service process

From the repository root, run these commands on your GPU machine. Wait for `All services ready` and keep this terminal open. The first command with `--check` checks imports, paths and command arguments. The second loads the weights.

```bash
source ./paths.local.sh
cd "$SPAVLA_ROOT/scene_graph_pipeline"
source .venv/bin/activate
export PYTHONPATH="$DEPS/da3/src:$DEPS/cotracker:$DEPS/sam2:$DEPS/sam3:${PYTHONPATH:-}"
python serve.py --weights "$WEIGHTS" --check
python serve.py --weights "$WEIGHTS" --logs "$WORK/services"
```

<a id="build"></a>
## 3. Terminal B · generate and check graphs

Use a second terminal on the **same machine**, with the same filesystem, local ports, sockets and paths. Begin in the repository root. Choose a new output directory for each build.

```bash
source ./paths.local.sh
cd "$SPAVLA_ROOT/scene_graph_pipeline"
source .venv/bin/activate
python scene_graph.py build bridge --root "$BRIDGE_ROOT" --objects "$OBJECTS" \
  --episodes "$EPISODES" --workers 2 --output "$WORK/raw/bridge"
python check_graphs.py --graphs "$WORK/raw/bridge" --root "$BRIDGE_ROOT" \
  --episodes "$EPISODES" --require-all --report "$WORK/checked.json"
```

The default uses SAM 3.1 for every object frame. The gripper tracker may use Grounded SAM 2 on empty detections. The optional keyframe path requires `--backend grounded_sam2` on **both** service commands and on `scene_graph.py build`. Stop terminal A with Ctrl+C when the build is complete.
<a id="quality"></a>
## 4. Read the outputs

| Artifact | What it tells you |
| --- | --- |
| `episode_000001_annotation.json` | `success`, instances, frame-indexed trajectories, static edges and dynamic samples under `scene_graph_v3`. Missing trajectory coordinates use `null`. Check the validity mask. |
| `episode_000001_hybrid_scene_graph_masks.npz` | `labels` and `masks` in track × frame × height × width order. The number of masks can differ from retained graph instances. |
| `scene_graph_v3_evaluation.json` | Per-episode target validation, rejection reasons and overall quality counts. |
| `$WORK/checked.json` | Source length, frames with masks, distances and scale status after reopening each pair. |

1. **Coverage.** With `--require-all`, the checker verifies that each requested episode has valid distances and a nonempty mask on every frame. For mixed batches, omit the flag and inspect the per-episode results.
2. **Relation quality.** `valid_3d_measurements` counts valid distance samples. `trusted_3d_measurements` counts those that meet the relation confidence criteria.
3. **Absolute scale.** Read `scale_status` and `metric_verified` for the independent scale check. Use the original measurements for [distance processing](../annotation_pipeline/README.md#pool).

If `target_recovery_failed` appears, inspect the manipulated object name, occlusion and track continuity. Keep the rejected record for diagnosis. For a crash, check `$WORK/services/{da3,grounding,cotracker,sam2,sam3}.log`. Use accepted episode IDs in the [annotation tutorial](../annotation_pipeline/README.md#plan).

<a id="robots"></a>
## 5. Fractal, DROID and batch runs

**Fractal** uses `observation.images.image` at 3 Hz. Bridge uses `observation.images.image_0` at 5 Hz. For Fractal, substitute `fractal` in the inspect, inventory and build commands, use its own source root, inventory, IDs and output folder, and point the checker to that same root.

**DROID** needs calibrated multiview depth and hand-eye evidence. The 5 Hz subset samples source frames 0, 3, 6 and so on from 15 Hz recordings. Preserve the episode map. Use the helper commands below to inspect the required manifests and input formats.

```bash
for tool in build_droid_5hz_subset build_droid_robointer_index \
            build_droid_gt_manifest build_droid_wrist_hand_eye_manifest; do
  python -m "annotator.scripts.$tool" --help
done
```

Set `SPAVLA_DROID_CANDIDATE_MANIFEST`, `SPAVLA_DROID_ROBOINTER_INDEX`, `SPAVLA_ROBOINTER_LMDB`, `SPAVLA_ROBOINTER_SEGMENTATION_MAPPING` and `SPAVLA_ROBOINTER_SEGMENTATION_ROOT` according to [pipeline_config.py](annotator/configs/pipeline_config.py). Start `serve.py` with `--droid` to omit DA3, then use `scene_graph.py build droid` with the 5 Hz root and corresponding inventory. The supplied checker targets Bridge and Fractal. For DROID use the native runner's evaluation and keep the original three streams and verified camera bindings for QA.

For larger partitions set `SPAVLA_BRIDGE_DATASET` or `SPAVLA_FRACTAL_DATASET` and `SPAVLA_OBJECT_LIST_PATH`. Run `python -m annotator.scripts.run_scene_graph_v3_bridge_eval --help` for range and scheduling options. Use one output directory per partition.

<a id="tests"></a>
## 6. Run the tests

After installing the base requirements from step 1, run these tests in `scene_graph_pipeline/` without downloading model weights.

```bash
python -m pip install pytest
python -m pytest -q annotator/tests
```
