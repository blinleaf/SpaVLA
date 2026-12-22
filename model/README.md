# SpaVLA · Model

[Home](../README.md) · [Tutorial](../TUTORIAL.md) · English · [简体中文](README.zh-CN.md)

[Weights](#weights) · [Install](#setup) · [Inference](#inference) · [Train](#training) · [Evaluate](#evaluation)

The model uses frozen VGGT features at several depths, a Qwen3-VL backbone and a flow-matching action expert. The spatial mode resolves a target or destination from the first observation and conditions later action predictions on the same answer. Training on ManiSpatial skips both data-building modules.

<a id="weights"></a>
## 1. Get the weights

[SpaVLA-6B](https://huggingface.co/binwang02/SpaVLA-6B) contains the complete policy at step 20,000. The vision-language backbone, geometry and scene encoders, and action expert share one `model.safetensors` file. Keep the tokenizer and configuration files in the same directory.

[Configure paths](../TUTORIAL.md#paths), install the [model environment](#setup), then [download the checkpoint](../TUTORIAL.md#downloads). Verify the files from the repository root.

```bash
source ./paths.local.sh
ls "$SPAVLA_MODEL_PATH"/{model.safetensors,config.json,run_manifest.json}
ls "$SPAVLA_MODEL_PATH"/{vggt_config.json,dino_config.json,generation_config.json}
ls "$SPAVLA_MODEL_PATH"/{tokenizer.json,tokenizer_config.json,preprocessor_config.json,chat_template.jinja}
```

<a id="setup"></a>
## 2. Install the model environment

Use Linux, a CUDA 12.1 toolchain and a GPU that supports BF16. Set up [local paths](../TUTORIAL.md#paths) first. Run this block once from the repository root.

```bash
source ./paths.local.sh
mkdir -p "$WORK" "$DEPS"
conda create -n spavla python=3.10 -y
conda activate spavla
python -m pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 \
  --index-url https://download.pytorch.org/whl/cu121
python -m pip install "setuptools<81" wheel packaging ninja psutil einops
python -m pip install --no-build-isolation flash-attn==2.7.4.post1
python -m pip install -r model/requirements.txt
python -m pip install --no-deps -e model/Qwen3-VL/qwen-vl-utils
git clone https://github.com/facebookresearch/vggt.git "$DEPS/vggt"
git -C "$DEPS/vggt" checkout --detach a288dd0f14786c93483e45524328726ab7b1b4ce
python -m pip install --no-deps -e "$DEPS/vggt"
python -m pip check
```

The launcher uses a private copy of Transformers 5.0.0 to load the SpaVLA geometry layers. It deletes the copy on exit and leaves your environment unchanged. In a new shell, activate `spavla` or set `SPAVLA_PYTHON` in `paths.local.sh` to the absolute path printed by `command -v python` in that environment.

<a id="inference"></a>
## 3. Predict actions from a Fractal frame

The example uses the first frame of episode 0 in the Fractal split of ManiSpatial-565K (RT-1 source episode 2). The Google Robot sees an object in a white bowl.

![Google Robot view of the white bowl](examples/fractal.png)

**Instruction**　Pick the object from the white bowl.

**SpaVLA**　Pick the red apple from the white bowl.

With the [model environment](#setup) and [checkpoint](#weights) ready, run this command from the repository root. Keep local port `5556` free.

```bash
bash run.sh demo
```

The instruction never names the apple. SpaVLA identifies it from the image, then predicts actions conditioned on that answer. The launcher saves [the full response](https://github.com/blinleaf/SpaVLA/blob/main/model/examples/demo.json) in `prediction.json` and stops the server.

```json
{
  "shape": [4, 7],
  "answer_generated": true,
  "answer": "Pick the red apple from the white bowl."
}
```

`actions` contains the first four steps of a 16-step prediction. Each row gives three translation components, three rotation-vector components and the gripper command. For closed-loop evaluation, see [SimplerEnv-Spatial](#evaluation).

<a id="client"></a>
### Use your own image

Supply an image and an English instruction that matches the scene. You can skip the dataset download. Paths are relative to the repository root or absolute.

```bash
bash run.sh demo --image ./table.png \
  --instruction "Place the red cup to the left of the plate."
```

### Keep the policy server running

```bash
bash run.sh serve
```

Use this only for a separate client. The [example client](https://github.com/blinleaf/SpaVLA/blob/main/model/examples/predict_image.py) sends `ping`, `reset` and `predict`. Reset at the beginning of each new episode even if the instruction is unchanged. Later calls reuse the first answer with fresh images. The server uses pickle and shares the episode state, so connect a single trusted client over localhost. Stop it with Ctrl+C before running a demo or benchmark.

<a id="training"></a>
## 4. Fine-tune the policy

Fine-tune the [20,000-step policy](#weights) on [ManiSpatial-565K](https://huggingface.co/datasets/binwang02/ManiSpatial-565K). Start with the [Fractal split](../TUTORIAL.md#train) and point `MANI` to the parent directory of the datasets.

```bash
bash run.sh train-smoke
```

The launcher aligns questions with 16-step action windows, runs one optimizer step on a single GPU and checks the loss and gradient norm. Look for `Step 1 complete` and open `trained/trainer_state.json` in the run directory to inspect the log. Use `train` to save weights.

### Train on all three datasets

Download Bridge, Fractal and DROID in the same LeRobot version. The following example uses eight GPUs and saves a checkpoint every 1,000 steps. Set `NPROC_PER_NODE` for the available GPUs.

```bash
NPROC_PER_NODE=8 bash run.sh train --max_steps 20000 --save_steps 1000 --report_to none
```

To try your trained policy, set `SPAVLA_CHECKPOINT` in `paths.local.sh` to the absolute path of `trained/` inside the run directory, then run `bash run.sh demo`.

<a id="shell"></a>
### Customize a training run

Skip this section for `run.sh`. To call the trainer directly or use a [new export](../TUTORIAL.md#export-ready), open a shell at the repository root. These commands create a persistent, project-local copy of Transformers.

```bash
source ./paths.local.sh
conda activate spavla
cd "$SPAVLA_ROOT/model"
TR_DIR=$(python -c "import pathlib, transformers; print(pathlib.Path(transformers.__file__).parent)")
mkdir -p outputs/python
cp -a "$TR_DIR" outputs/python/
cp transformer_sync/*.py outputs/python/transformers/models/qwen3_vl/
export PYTHONPATH="$PWD/outputs/python:$FT:$PWD/Qwen3-VL/qwen-vl-utils/src:${PYTHONPATH:-}"
```

For the downloaded split, choose the robots you want and create a new training directory. The script uses the [training template](https://github.com/blinleaf/SpaVLA/blob/main/model/Qwen3-VL/qwen-vl-finetune/configs/manispatial/template.yaml) and links videos and Parquet files in place. Keep the source files available. If you already have `DATA_CONFIG` from your own export, skip to the [optimizer check](#optimizer).

```bash
ROBOTS=(bridge fractal droid)
python "$FT/scripts/prepare_manispatial.py" --source "$MANI" \
  --robots "${ROBOTS[@]}" --output "$WORK/training"
export DATA_CONFIG="$WORK/training/train.yaml"
head -n 10 "$DATA_CONFIG"
```

<a id="optimizer"></a>
### Try a custom dataset

Set `DATA_CONFIG` to the generated `train.yaml` and run a single step on one GPU.

```bash
SMOKE_TEST=1 OUTPUT_DIR="$WORK/smoke" bash "$FT/scripts/train_stage3_spavla.sh"
```

<a id="evaluation"></a>
## 5. Evaluate SpaVLA on SimplerEnv-Spatial

This example uses the SpaVLA checkpoints. To evaluate your own policy, follow the [SimplerEnv-Spatial guide](https://github.com/blinleaf/SimplerEnv-Spatial).

<a id="sim-setup"></a>
### Install the simulator once

Start at the repository root after [model setup](#setup). Use a machine with NVIDIA GPU rendering and a working Vulkan driver. The simulator has its own Python environment. The launcher runs the policy in the model environment and the benchmark with `SIMPLER_PYTHON` on the same machine. No robot dataset is needed.

```bash
source ./paths.local.sh
git clone https://github.com/blinleaf/SimplerEnv-Spatial.git "$SIMPLER_ROOT"
git -C "$SIMPLER_ROOT" checkout --detach 1272e7ba1d08984dd7855f44154aa86ea9ef484b
bash "$SIMPLER_ROOT/run.sh" setup
```

For an existing installation, skip the block above and set `SIMPLER_ROOT` to the repository and `SIMPLER_PYTHON` to the simulator's Python executable. By default the simulator reads assets from `$SIMPLER_ROOT/ManiSkill2_real2sim/data`. Set `MS2_REAL2SIM_ASSET_DIR` if you keep them elsewhere. Check that the folder contains the scene assets and textures.

Setup verifies 11 camera overlays and downloads any missing files.

<a id="sim-check"></a>
### Check rendering and policy calls

Run each command below from the repository root with the model environment active. Start with one episode per task, capped at two simulator steps. The launcher starts a local policy server, runs the client, checks all 20 task reports and stops the server. Keep port `5556` free.

```bash
bash run.sh eval-smoke
```

After `20 tasks checked`, preview three full episodes per task, 60 in total.

```bash
bash run.sh eval-60
```

<a id="sim-full"></a>
### Run all 1,440 episodes

```bash
bash run.sh eval
```

The policy answers once at the first frame of each episode and replans every four actions from the current view. Each run has a separate directory under `WORK`.

```text
eval-XXXXXXXX/
├── server.log
├── */*_aggregate.json
└── summary.json
```

<a id="sim-score"></a>
### Read or recompute the scores

The launcher scores a full run automatically. To recompute the scores from saved records, use the run directory printed at startup.

```bash
bash run.sh score /path/to/eval-XXXXXXXX
```

Each task score is the success rate over 72 trials. `SRef` and `SRsn` average the ten task scores in each group. `Avg` averages all 20. The terminal displays percentages. In `summary.json`, scores are fractions and `incomplete` lists any missing trials.

### Action decoding

The launcher selects the first row. Google Robot uses the same action table in both environments. For a [standalone server](#inference), use the settings for your simulator.

| Environment | `--stats` | `--answer-mode` |
| --- | --- | --- |
| SimplerEnv-Spatial · Google | `stats/google_robot_bf16.npz` | `first_frame_fixed` |
| SimplerEnv · Google VM/VA | `stats/google_robot_bf16.npz` | `action_only` |
| SimplerEnv · WidowX | `stats/widowx_bridge_stats.json` | `action_only` |

The [Google Robot decoder](Qwen3-VL/qwen-vl-finetune/scripts/prepare_google_action_table.py) maps BF16 predictions to controller actions using the training and inference quantiles. It rounds the six pose components to FP32 before converting their ranges and decodes gripper openness using the inference bounds.
