# Quickstart

[Home](README.md) · English · [简体中文](TUTORIAL.zh-CN.md)

[Paths](#paths) · [Downloads](#downloads) · [Inference](#image) · [Training](#train) · [Evaluation](#eval) · [Scene graphs](#bridge) · [Troubleshooting](#problems)

<a id="inputs"></a>
## Pick a starting point

Run the commands from the directory containing `run.sh` on a Linux workstation or GPU server. Choose one task. The model, simulator and data pipelines have separate environments.

| Goal | Prepare once | Run |
| --- | --- | --- |
| [Try a prediction](#image) | [Model environment](model/README.md#setup) and SpaVLA-6B. The Fractal image is included. | `bash run.sh demo` |
| [Fine-tune the policy](#train) | SpaVLA-6B and the Fractal split of ManiSpatial-565K | `bash run.sh train-smoke` |
| [Test in simulation](#eval) | Inference weights and [SimplerEnv-Spatial](model/README.md#sim-setup) | `bash run.sh eval-smoke` |
| [Process a recording](#bridge) | Bridge v3.0 split and [graph services](scene_graph_pipeline/README.md#services) | `bash run.sh graph` |

<a id="paths"></a>
## Set your paths once

```bash
cp -n paths.example.sh paths.local.sh
```

Edit [the template](paths.example.sh) in your local copy. Use absolute paths. Leave unrelated entries alone. `run.sh` reads `paths.local.sh` at startup, creates a unique directory under `WORK` and prints its path. Use `source ./paths.local.sh` before running individual tools by hand.

<a id="downloads"></a>
## Download the files for your task

By default, `ASSETS` points to `$HOME/spavla-assets`. The names below are local conventions. Change the paths if your checkpoint directories have different names.

| Download | Local path | What it provides |
| --- | --- | --- |
| [SpaVLA-6B](https://huggingface.co/binwang02/SpaVLA-6B) | `SPAVLA_MODEL_PATH` → `$ASSETS/SpaVLA-6B` | The 20,000-step policy, tokenizer and configs for inference, evaluation and fine-tuning |
| [ManiSpatial-565K](https://huggingface.co/datasets/binwang02/ManiSpatial-565K) | `MANI` → `$ASSETS/ManiSpatial-565K/v3.0` | Fractal for the training check, all three splits for joint training, Bridge for the scene graph walkthrough |
| [Scene graph weights](scene_graph_pipeline/README.md#services) | `WEIGHTS` | Only for building graphs from raw recordings |

Activate the [model environment](model/README.md#setup) and download SpaVLA-6B into one directory. The checkpoint includes the VLM, VGGT, DINOv2 and the action expert.

```bash
source ./paths.local.sh
hf download binwang02/SpaVLA-6B --local-dir "$SPAVLA_MODEL_PATH"
```

<a id="image"></a>
## Predict from a Fractal image

The [Fractal example](model/README.md#inference) uses the first frame of a Google Robot demonstration. The image is included in the repository. Run the command below from the repository root.

```bash
bash run.sh demo
```

The prompt is *Pick the object from the white bowl.* Open `prediction.json` to see which object the policy identified and the four actions it predicted. You can also [use your own image](model/README.md#client).

<a id="train"></a>
## Train on ManiSpatial-565K

Set `MANI` to the parent directory of the datasets. Download the Fractal split for the one-step training check.

```bash
source ./paths.local.sh
hf download binwang02/ManiSpatial-565K --repo-type dataset \
  --include 'v3.0/ManiSpatial-565K-fractal/*' --local-dir "$(dirname "$MANI")"
```

```text
$MANI/ManiSpatial-565K-fractal/
├── meta/{info.json,tasks.parquet,episodes/}
├── data/
├── videos/
└── annotations/{episodes.jsonl,spatial_qa.jsonl}
```

```bash
bash run.sh train-smoke
```

Look for `Step 1 complete` and inspect `trained/trainer_state.json`. Continue to [joint training and checkpoints](model/README.md#training) when ready.

<a id="eval"></a>
## Test the policy in simulation

To test your own policy, use the [independent benchmark](https://github.com/blinleaf/SimplerEnv-Spatial).

To test SpaVLA, after [installing SimplerEnv-Spatial](model/README.md#sim-setup), check all 20 tasks with two simulator steps per task.

```bash
bash run.sh eval-smoke
```

Once `20 tasks checked` appears, continue to [60 episodes or the full benchmark](model/README.md#sim-check).

<a id="bridge"></a>
## Build a scene graph from Bridge

The scene graph walkthrough uses Bridge source episode 1, a 45-frame recording of a block-stacking task. It is episode 0 in the exported subset. Download this split and inspect the annotations before building the graph.

```bash
source ./paths.local.sh
hf download binwang02/ManiSpatial-565K --repo-type dataset \
  --include 'v3.0/ManiSpatial-565K-bridge/*' --local-dir "$(dirname "$MANI")"
```

```bash
source ./paths.local.sh
python - "$MANI/ManiSpatial-565K-bridge/annotations" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
with (root / "episodes.jsonl").open() as f:
    episode = json.loads(next(f))
print(episode["episode_index"], episode["source_episode_index"], episode["num_qa"])
with (root / "spatial_qa.jsonl").open() as f:
    for line in f:
        q = json.loads(line)
        if q["episode_index"] != episode["episode_index"]:
            break
        print(q["id"], q["question"], q["answer"], sep="\n")
PY
```

### Generate the scene graph

Install the [graph dependencies](scene_graph_pipeline/README.md#quick). With the default paths, the launcher extracts the 45 frames of source episode 1 to `$WORK/bridge-example` and reads the [sample inventory](scene_graph_pipeline/examples/bridge.json). To use your own recordings, point `BRIDGE_ROOT` to the [per-episode directory](scene_graph_pipeline/README.md#inspect).

```bash
bash run.sh graph
```

Open `checked.json` and check that `frames_with_masks` is 45. See [graph outputs](scene_graph_pipeline/README.md#quality) for the distance and tracking fields.

<a id="export-ready"></a>
### Train on your own export

Use [the annotation guide](annotation_pipeline/README.md#plan) to review the proposed questions and [validate the export](annotation_pipeline/README.md#export). Once `VALIDATED` lists `bridge`, open a [model shell](model/README.md#shell) and run the following. The script generates a local training config and keeps the source videos in place.

```bash
grep -qx bridge "$WORK/release/VALIDATED" &&
  python "$FT/scripts/prepare_manispatial.py" \
    --source "$WORK/release/v3.0" --robots bridge --output "$WORK/bridge-train" &&
  export DATA_CONFIG="$WORK/bridge-train/train.yaml"
```

Start with the [single-step check](model/README.md#optimizer). Small exports may yield too few complete 16-step windows for a distributed batch.

<a id="problems"></a>
## Troubleshooting

| Symptom | First check |
| --- | --- |
| Missing weights or tokenizer | Check that `SPAVLA_MODEL_PATH` contains the [weights, tokenizer and configs](model/README.md#weights). |
| Wrong Transformers version | Activate `spavla` or check `SPAVLA_PYTHON` in `paths.local.sh`. |
| No `meta/info.json` | `MANI` contains dataset directories. `BRIDGE_ROOT` directly contains raw Bridge files. |
| Service fails to start | Read `server.log` in the printed run directory. Close your standalone server before running a demo. |
| Simulation fails | Check Vulkan, `SIMPLER_PYTHON` and the [asset directory](model/README.md#sim-setup). |
| Target rejected | Compare the [object inventory](scene_graph_pipeline/README.md#inspect) with the actual frames. |
