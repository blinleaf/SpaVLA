# SpaVLA · 模型

[首页](../README.zh-CN.md) · [总教程](../TUTORIAL.zh-CN.md) · [English](README.md) · 简体中文

[权重](#weights) · [安装](#setup) · [推理](#inference) · [训练](#training) · [评测](#evaluation)

模型将冻结的 VGGT 多层特征与 Qwen3-VL 主干融合，使用流匹配动作专家预测动作。空间模式下，模型根据第一帧观测确定目标或目的地，再用该回答引导后续动作。使用 ManiSpatial 训练时可跳过两个数据构建模块。

<a id="weights"></a>
## 1. 下载权重

[SpaVLA-6B](https://huggingface.co/binwang02/SpaVLA-6B) 提供第 20,000 步的完整策略。视觉语言主干、几何与场景编码器和动作专家的权重都在一个 `model.safetensors` 文件里。分词器和配置文件与权重放在同一目录。

[配置路径](../TUTORIAL.zh-CN.md#paths)，安装[模型环境](#setup)，再[下载权重](../TUTORIAL.zh-CN.md#downloads)。在仓库根目录检查文件。

```bash
source ./paths.local.sh
ls "$SPAVLA_MODEL_PATH"/{model.safetensors,config.json,run_manifest.json}
ls "$SPAVLA_MODEL_PATH"/{vggt_config.json,dino_config.json,generation_config.json}
ls "$SPAVLA_MODEL_PATH"/{tokenizer.json,tokenizer_config.json,preprocessor_config.json,chat_template.jinja}
```

<a id="setup"></a>
## 2. 安装模型环境

使用 Linux、CUDA 12.1 工具链和支持 BF16 的 GPU。先[设置本地路径](../TUTORIAL.zh-CN.md#paths)。下面这组命令在仓库根目录运行一次即可。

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

启动器会临时复制一份 Transformers 5.0.0，在副本中加载 SpaVLA 的几何特征模块，退出时删除副本。新终端里激活 `spavla` 即可。也可以把该环境中 `command -v python` 打印的绝对路径填到 `paths.local.sh` 的 `SPAVLA_PYTHON`，以后无需切换环境。

<a id="inference"></a>
## 3. 用 Fractal 首帧预测动作

示例取自 ManiSpatial-565K 的 Fractal 子集，使用第 0 条轨迹的首帧，对应 RT-1 原始轨迹 2。Google Robot 面前的白碗里放着一个物体。

![Google Robot 视角下的白碗](examples/fractal.png)

**指令**　Pick the object from the white bowl.

**SpaVLA**　Pick the red apple from the white bowl.

准备好[模型环境](#setup)和[权重](#weights)，在仓库根目录执行以下命令。请留出本机端口 `5556`。

```bash
bash run.sh demo
```

指令没有说出物体名称。SpaVLA 从画面中识别出红苹果，再根据这个回答预测动作。启动器将[完整结果](https://github.com/blinleaf/SpaVLA/blob/main/model/examples/demo.json)写入 `prediction.json` 后自动关闭服务。

```json
{
  "shape": [4, 7],
  "answer_generated": true,
  "answer": "Pick the red apple from the white bowl."
}
```

`actions` 包含 16 步预测中的前四步，每行依次是三个平移分量、三个旋转向量分量和一个夹爪指令。闭环评测见 [SimplerEnv-Spatial](#evaluation)。

<a id="client"></a>
### 换成自己的图片

传入图片和与画面相符的英文指令即可，无需下载数据集。图片可以用绝对路径，也可以用相对于仓库根目录的路径。

```bash
bash run.sh demo --image ./table.png \
  --instruction "Place the red cup to the left of the plate."
```

### 单独启动策略服务

```bash
bash run.sh serve
```

仅在自行接入客户端时需要此命令。[示例客户端](https://github.com/blinleaf/SpaVLA/blob/main/model/examples/predict_image.py) 依次发送 `ping`、`reset` 和 `predict`。每条新轨迹开始时都要重置，即使指令相同。后续请求会结合首帧回答和新图像重新规划。服务使用 pickle 并共享轨迹状态，请只连接一个可信的本机客户端。运行一键推理或评测前，先用 Ctrl+C 停止独立服务。

<a id="training"></a>
## 4. 微调动作策略

以[第 20,000 步的策略](#weights)为起点，在 [ManiSpatial-565K](https://huggingface.co/datasets/binwang02/ManiSpatial-565K) 上微调。先下载 [Fractal 子集](../TUTORIAL.zh-CN.md#train)，并将 `MANI` 指向各数据集目录的上一级。

```bash
bash run.sh train-smoke
```

启动器把问答与 16 步动作窗口对齐，在单卡上运行一个训练步，并检查损失和梯度范数。看到 `Step 1 complete` 后，在运行目录的 `trained/trainer_state.json` 中查看训练记录。需要保存权重时使用 `train`。

### 使用三个数据集训练

下载同一 LeRobot 版本的 Bridge、Fractal 和 DROID。下面的例子使用八张 GPU，每 1,000 步保存一次权重。可按设备数量调整 `NPROC_PER_NODE`。

```bash
NPROC_PER_NODE=8 bash run.sh train --max_steps 20000 --save_steps 1000 --report_to none
```

要试用训练得到的策略，将 `paths.local.sh` 中的 `SPAVLA_CHECKPOINT` 设为本次运行目录下 `trained/` 的绝对路径，再执行 `bash run.sh demo`。

<a id="shell"></a>
### 自定义训练配置

使用 `run.sh` 时可以跳过本节。若要直接调用训练脚本或使用[自建数据](../TUTORIAL.zh-CN.md#export-ready)，从仓库根目录打开终端。下面的命令会在项目内保留一份独立的 Transformers 副本。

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

使用下载的数据时，选择需要的机器人并新建训练目录。脚本根据[训练模板](https://github.com/blinleaf/SpaVLA/blob/main/model/Qwen3-VL/qwen-vl-finetune/configs/manispatial/template.yaml)生成配置，以符号链接引用视频和 Parquet 文件，训练期间请保留原始数据。自建导出已经生成 `DATA_CONFIG` 时，直接进入[优化器检查](#optimizer)。

```bash
ROBOTS=(bridge fractal droid)
python "$FT/scripts/prepare_manispatial.py" --source "$MANI" \
  --robots "${ROBOTS[@]}" --output "$WORK/training"
export DATA_CONFIG="$WORK/training/train.yaml"
head -n 10 "$DATA_CONFIG"
```

<a id="optimizer"></a>
### 试跑自定义数据

将 `DATA_CONFIG` 指向生成的 `train.yaml`，在一张 GPU 上运行一步。

```bash
SMOKE_TEST=1 OUTPUT_DIR="$WORK/smoke" bash "$FT/scripts/train_stage3_spavla.sh"
```

<a id="evaluation"></a>
## 5. 用 SpaVLA 评测 SimplerEnv-Spatial

本节使用 SpaVLA 权重。若要评测自己的策略，请直接使用 [SimplerEnv-Spatial 通用评测教程](https://github.com/blinleaf/SimplerEnv-Spatial)。

<a id="sim-setup"></a>
### 首次安装模拟器

先完成[模型安装](#setup)，在支持 NVIDIA GPU 渲染和 Vulkan 的机器上，从仓库根目录执行。模拟器使用独立环境。启动器在同一台机器上用模型环境运行策略，用 `SIMPLER_PYTHON` 运行仿真，无需机器人训练数据。

```bash
source ./paths.local.sh
git clone https://github.com/blinleaf/SimplerEnv-Spatial.git "$SIMPLER_ROOT"
git -C "$SIMPLER_ROOT" checkout --detach 1272e7ba1d08984dd7855f44154aa86ea9ef484b
bash "$SIMPLER_ROOT/run.sh" setup
```

已有环境时，跳过上面的安装命令，把 `SIMPLER_ROOT` 指向评测仓库，`SIMPLER_PYTHON` 指向模拟器环境中的 Python 可执行文件。场景和纹理资源默认放在 `$SIMPLER_ROOT/ManiSkill2_real2sim/data`，放在其他位置时请设置 `MS2_REAL2SIM_ASSET_DIR`。

安装脚本补齐并校验 11 张相机背景图。

<a id="sim-check"></a>
### 检查渲染与策略调用

下面的命令都在仓库根目录、模型环境下执行。先让每个任务跑一条轨迹，最多执行两步。启动器会自动启动本机策略服务、运行客户端、检查 20 份报告并关闭服务。请留出本机端口 `5556`。

```bash
bash run.sh eval-smoke
```

看到 `20 tasks checked` 后，每个任务可以先跑 3 条完整轨迹，共 60 条。

```bash
bash run.sh eval-60
```

<a id="sim-full"></a>
### 完整评测 1,440 条轨迹

```bash
bash run.sh eval
```

每条轨迹的首帧生成一次回答，之后每执行四步就用新画面重新规划。每次运行都在 `WORK` 下建立独立目录。

```text
eval-XXXXXXXX/
├── server.log
├── */*_aggregate.json
└── summary.json
```

<a id="sim-score"></a>
### 查看与复算分数

完整评测结束后自动计分。用已有记录复算时，将下面的路径换成启动时打印的运行目录。

```bash
bash run.sh score /path/to/eval-XXXXXXXX
```

每个任务的得分为 72 次试验的成功率。`SRef` 和 `SRsn` 各自平均组内 10 个任务，`Avg` 平均全部 20 个任务。终端显示百分比。`summary.json` 以 0 到 1 的比例保存得分，`incomplete` 列出尚待补跑的试验。

### 动作解码

一键评测默认使用第一行。Google Robot 在两个环境中共用同一份动作解码表。[单独启动服务](#inference)时，按仿真环境选择统计文件和推理模式。

| Environment | `--stats` | `--answer-mode` |
| --- | --- | --- |
| SimplerEnv-Spatial · Google | `stats/google_robot_bf16.npz` | `first_frame_fixed` |
| SimplerEnv · Google VM/VA | `stats/google_robot_bf16.npz` | `action_only` |
| SimplerEnv · WidowX | `stats/widowx_bridge_stats.json` | `action_only` |

[Google Robot 解码器](Qwen3-VL/qwen-vl-finetune/scripts/prepare_google_action_table.py) 根据训练和推理分位数把 BF16 预测转换为控制器动作。六个位姿分量先按训练范围还原并舍入到 FP32，再转换到控制器范围。夹爪开合值直接按推理范围解码。
