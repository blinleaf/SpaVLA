# 快速上手

[首页](README.zh-CN.md) · [English](TUTORIAL.md) · 简体中文

[本地路径](#paths) · [下载](#downloads) · [推理](#image) · [训练](#train) · [评测](#eval) · [场景图](#bridge) · [常见问题](#problems)

<a id="inputs"></a>
## 选择起点

在 Linux 工作站或 GPU 服务器上，进入包含 `run.sh` 的项目根目录。按目标选择一项即可。模型、模拟器和数据管线各自使用独立环境。

| 目标 | 首次准备 | 运行 |
| --- | --- | --- |
| [预测动作](#image) | [模型环境](model/README.zh-CN.md#setup)和 SpaVLA-6B，仓库已附 Fractal 图片 | `bash run.sh demo` |
| [微调策略](#train) | SpaVLA-6B 和 ManiSpatial-565K 的 Fractal 子集 | `bash run.sh train-smoke` |
| [仿真评测](#eval) | 推理权重和 [SimplerEnv-Spatial](model/README.zh-CN.md#sim-setup) | `bash run.sh eval-smoke` |
| [生成场景图](#bridge) | Bridge v3.0 子集和[场景图服务](scene_graph_pipeline/README.zh-CN.md#services) | `bash run.sh graph` |

<a id="paths"></a>
## 首次配置路径

```bash
cp -n paths.example.sh paths.local.sh
```

编辑复制出的 `paths.local.sh`，对照[路径模板](paths.example.sh)只填写所需项，使用绝对路径。`run.sh` 每次都会读取配置，在 `WORK` 下新建独立目录并打印位置。手动运行分步命令前先执行 `source ./paths.local.sh`。

<a id="downloads"></a>
## 按需下载

`ASSETS` 默认为 `$HOME/spavla-assets`。下表使用建议的本地目录名。下载后的名称不同时，将路径指向实际目录即可。

| 下载 | 本地路径 | 用途 |
| --- | --- | --- |
| [SpaVLA-6B](https://huggingface.co/binwang02/SpaVLA-6B) | `SPAVLA_MODEL_PATH` → `$ASSETS/SpaVLA-6B` | 第 20,000 步的完整策略权重、分词器和配置，供推理、评测和微调使用 |
| [ManiSpatial-565K](https://huggingface.co/datasets/binwang02/ManiSpatial-565K) | `MANI` → `$ASSETS/ManiSpatial-565K/v3.0` | 单步训练使用 Fractal，联合训练使用三个子集，场景图教程使用 Bridge |
| [下载场景图权重](scene_graph_pipeline/README.zh-CN.md#services) | `WEIGHTS` | 仅从原始演示生成场景图时需要 |

激活[模型环境](model/README.zh-CN.md#setup)，下载 SpaVLA-6B。主模型文件已包含视觉语言主干、VGGT、DINOv2 和动作专家的权重。

```bash
source ./paths.local.sh
hf download binwang02/SpaVLA-6B --local-dir "$SPAVLA_MODEL_PATH"
```

<a id="image"></a>
## 用 Fractal 首帧预测动作

[Fractal 示例](model/README.zh-CN.md#inference)使用 Google Robot 演示的首帧。图片已随代码提供，在仓库根目录运行下方命令即可。

```bash
bash run.sh demo
```

指令是 *Pick the object from the white bowl.* 打开 `prediction.json`，可以看到模型识别出的物体和预测的四步动作。也可以[换成自己的图片](model/README.zh-CN.md#client)。

<a id="train"></a>
## 用 ManiSpatial-565K 训练

将 `MANI` 指向各数据集目录的上一级。先下载 Fractal 子集，运行单步训练检查。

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

看到 `Step 1 complete` 后，在 `trained/trainer_state.json` 查看训练记录。下一步可进行[联合训练并保存权重](model/README.zh-CN.md#training)。

<a id="eval"></a>
## 在仿真中评测策略

评测自己的策略请直接使用 [SimplerEnv-Spatial 通用评测教程](https://github.com/blinleaf/SimplerEnv-Spatial)。

评测 SpaVLA 时，完成 [SimplerEnv-Spatial 安装](model/README.zh-CN.md#sim-setup)后，先让每个任务运行两步，检查 20 个仿真场景和模型通信。

```bash
bash run.sh eval-smoke
```

看到 `20 tasks checked` 后，继续[运行 60 条轨迹或完整评测](model/README.zh-CN.md#sim-check)。

<a id="bridge"></a>
## 用 Bridge 生成场景图

建图教程使用 Bridge 原始轨迹 1，共 45 帧，任务为堆叠积木。它在导出的子集中编号为 0。先下载该子集并查看对应标注。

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

### 生成场景图

安装[场景图依赖](scene_graph_pipeline/README.zh-CN.md#quick)。使用默认路径时，启动器会将原始轨迹 1 的 45 帧提取到 `$WORK/bridge-example`，并读取[示例物体清单](scene_graph_pipeline/examples/bridge.json)。使用自有录制时，将 `BRIDGE_ROOT` 指向[按轨迹存储的目录](scene_graph_pipeline/README.zh-CN.md#inspect)。

```bash
bash run.sh graph
```

打开 `checked.json`，检查 `frames_with_masks` 是否为 45。距离与跟踪字段见[结果解读](scene_graph_pipeline/README.zh-CN.md#quality)。

<a id="export-ready"></a>
### 把自己的标注用于训练

先[检查候选问题](annotation_pipeline/README.zh-CN.md#plan)，完成标注，再[导出并校验](annotation_pipeline/README.zh-CN.md#export)。确认 `VALIDATED` 中包含 `bridge` 后，打开[模型终端](model/README.zh-CN.md#shell)执行下方命令，生成训练配置。视频仍从原位置读取。

```bash
grep -qx bridge "$WORK/release/VALIDATED" &&
  python "$FT/scripts/prepare_manispatial.py" \
    --source "$WORK/release/v3.0" --robots bridge --output "$WORK/bridge-train" &&
  export DATA_CONFIG="$WORK/bridge-train/train.yaml"
```

先运行[单步检查](model/README.zh-CN.md#optimizer)。小规模导出中，完整的 16 步窗口可能不足以组成分布式批次。

<a id="problems"></a>
## 常见问题

| 现象 | 先检查这里 |
| --- | --- |
| 找不到权重或分词器 | 检查 `SPAVLA_MODEL_PATH` 下的[权重、分词器和配置文件](model/README.zh-CN.md#weights)是否齐全。 |
| Transformers 版本不匹配 | 激活 `spavla`，或检查 `paths.local.sh` 里的 `SPAVLA_PYTHON`。 |
| 缺少 `meta/info.json` | `MANI` 下放各子集，`BRIDGE_ROOT` 下直接放原始 Bridge 文件。 |
| 服务启动失败 | 查看本次运行目录里的 `server.log`。一键推理前先关闭自己启动的独立服务。 |
| 仿真无法启动 | 检查 Vulkan、`SIMPLER_PYTHON` 和[场景资源目录](model/README.zh-CN.md#sim-setup)。 |
| 操作目标被拒绝 | 对照采样帧检查[物体清单](scene_graph_pipeline/README.zh-CN.md#inspect)中的目标名称。 |
