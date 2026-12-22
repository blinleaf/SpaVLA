# ManiSpatial · 场景图生成

[首页](../README.zh-CN.md) · [总教程](../TUTORIAL.zh-CN.md) · [English](README.md) · 简体中文

[检查输入](#inspect) · [权重和服务](#services) · [生成](#build) · [解读输出](#quality) · [其他机器人](#robots) · [测试](#tests)

场景图记录演示中物体的运动、夹爪的交互对象和距离变化。可以用随附的物体清单处理 ManiSpatial-565K 的第一条 Bridge 演示，也可以提供自己的录制与物体清单。

<a id="quick"></a>
## 一键生成 Bridge 轨迹 1 的场景图

下载 [ManiSpatial-565K v3.0](../TUTORIAL.zh-CN.md#downloads) 的 Bridge 子集。使用默认配置时，启动器会在首次运行时提取原始轨迹 1。首次使用先完成[环境安装](#inspect)、[权重下载](#services)和 [GPU 依赖配置](patches/README.zh-CN.md)。包内附有[轨迹 1 的物体清单](examples/bridge.json)。在仓库根目录运行下方命令。

```bash
bash run.sh graph
```

启动器会检查输入、启动五个服务、生成场景图、重新打开文件校验，最后关闭本次启动的服务。输出目录中有 `raw/bridge/` 和 `checked.json`。轨迹 1 的 `success` 应为真，`frames_with_masks` 应为 45。使用距离标注前请看[结果解读](#quality)。

下面介绍如何检查其他轨迹，以及如何单独运行各个服务。

<a id="inspect"></a>
## 1. 在 CPU 上检查原始数据

先完成[路径配置](../TUTORIAL.zh-CN.md#paths)。使用 Linux、Python 3.11 和 FFmpeg，从仓库根目录创建独立环境。检查轨迹时无需启动 GPU 服务或调用模型接口。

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

示例直接复制前 45 帧视频，不重新编码，保留原始轨迹编号、动作、状态和时间戳。使用自有数据时，将 `BRIDGE_ROOT` 指向包含 `meta/`、`data/` 和 `videos/` 的目录。每条轨迹单独存放一个 Parquet 文件，每个相机每条轨迹对应一个视频。读取器检查帧序、图像尺寸、状态、动作和轨迹长度。

### 准备物体清单

更换演示时，修改 `paths.local.sh` 里的 `EPISODES` 和 `OBJECTS`。使用下方生成的清单时，在该文件中写入 `export OBJECTS="$WORK/inventory/object_list.json"`。修改后在 `scene_graph_pipeline/` 下执行 `source ../paths.local.sh`。

已有审核过的物体清单时，将 `paths.local.sh` 中的 `OBJECTS` 指向该 JSON，跳过模板生成。否则运行下方命令，每条轨迹最多抽取 5 帧并生成可编辑的清单。

```bash
python inventory.py bridge --root "$BRIDGE_ROOT" --episodes "$EPISODES" \
  --output "$WORK/inventory"
```

**继续之前请填写 `$WORK/inventory/object_list.json`。** 离线模板中的物体列表默认为空。逐条查看采样帧及提示词，保留原始编号，为支撑面和可见物体填写简短的英文名词短语。`interaction_object` 的名称应与 `objects` 中的一项完全一致。编辑时保留其他轨迹和元数据。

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

检查打印的目标是否符合演示。可选的 `inventory.py --online` 会把采样帧和指令发送给视觉模型接口，需设置 `OBJECT_API_BASE_URL`、`OBJECT_MODEL` 和 `OBJECT_API_KEY`。该模式请另选新输出路径，并在使用前检查生成的名称。

<a id="services"></a>
## 2. 下载权重并启动服务

按表中相对路径将权重放入 `$WEIGHTS`。前两个模型保留原仓库的配置文件以及配套的分词器文件。SAM 3.1 需按模型页面说明获取访问权限。

| 下载入口 | `$WEIGHTS` 下的路径 | 可选解释器变量 |
| --- | --- | --- |
| [Depth Anything 3 Metric](https://huggingface.co/depth-anything/DA3METRIC-LARGE/tree/main) | `DA3METRIC-LARGE/` | `DA3_PYTHON` |
| [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base/tree/main) | `grounding-dino-base/` | `GROUNDING_PYTHON` |
| [CoTracker3 Offline](https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth) | `scaled_offline.pth` | `COTRACKER_PYTHON` |
| [SAM 2.1 Hiera Large](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) | `sam2.1_hiera_large.pt` | `SAM2_PYTHON` |
| [SAM 3.1 Multiplex](https://huggingface.co/facebook/sam3.1/tree/main) | `sam3.1_multiplex.pt` | `SAM3_PYTHON` |

**首次启动前**先安装[指定版本的 GPU 依赖和两个补丁](patches/README.zh-CN.md)。使用一张可见 GPU，确保本机端口 5050、5051、5053 和服务所需的套接字路径空闲。两个 SAM 服务通过本地 Unix 套接字通信。各服务默认使用当前 Python，也可以用表中变量指定解释器的绝对路径。

### 终端 A · 服务进程

在 GPU 计算环境的仓库根目录执行以下命令。看到 `All services ready` 后保持该终端运行。带 `--check` 的命令检查导入、路径和参数，下一条命令才实际加载权重。

```bash
source ./paths.local.sh
cd "$SPAVLA_ROOT/scene_graph_pipeline"
source .venv/bin/activate
export PYTHONPATH="$DEPS/da3/src:$DEPS/cotracker:$DEPS/sam2:$DEPS/sam3:${PYTHONPATH:-}"
python serve.py --weights "$WEIGHTS" --check
python serve.py --weights "$WEIGHTS" --logs "$WORK/services"
```

<a id="build"></a>
## 3. 终端 B · 生成并校验场景图

在**同一台机器**中新开终端，确保文件系统、本机端口、套接字和路径一致。从仓库根目录开始，每次生成使用新的输出目录。

```bash
source ./paths.local.sh
cd "$SPAVLA_ROOT/scene_graph_pipeline"
source .venv/bin/activate
python scene_graph.py build bridge --root "$BRIDGE_ROOT" --objects "$OBJECTS" \
  --episodes "$EPISODES" --workers 2 --output "$WORK/raw/bridge"
python check_graphs.py --graphs "$WORK/raw/bridge" --root "$BRIDGE_ROOT" \
  --episodes "$EPISODES" --require-all --report "$WORK/checked.json"
```

默认逐帧使用 SAM 3.1 分割物体。夹爪检测为空时可由 Grounded SAM 2 补充。若选择关键帧传播模式，需给**两条服务命令和构建命令**都加上 `--backend grounded_sam2`。生成结束后可在终端 A 用 Ctrl+C 停止服务。
<a id="quality"></a>
## 4. 解读结果

| 文件 | 用途 |
| --- | --- |
| `episode_000001_annotation.json` | 查看 `success`、轨迹及 `scene_graph_v3` 下的实例、静态边与动态采样。缺失的轨迹坐标用 `null` 保留帧位，使用前检查有效性掩码。 |
| `episode_000001_hybrid_scene_graph_masks.npz` | 包含 `labels` 和按轨迹、帧、高、宽排列的 `masks`。掩码轨迹数可以与图中保留的实例数不同。 |
| `scene_graph_v3_evaluation.json` | 逐条目标验证、拒绝原因及汇总质量统计。 |
| `$WORK/checked.json` | 重新读取每组文件后，记录源轨迹长度、有掩码的帧数、距离数量和尺度状态。 |

1. **结构完整性**　`--require-all` 检查每条轨迹是否包含有效距离，以及每帧是否至少有一个非空掩码。混合批次可去掉此参数，逐条查看结果。
2. **关系质量**　`valid_3d_measurements` 统计有效距离采样数，`trusted_3d_measurements` 统计其中通过关系可信度判定的数量。
3. **绝对尺度**　查看 `scale_status` 和 `metric_verified` 了解独立尺度校验结果。[后续距离处理](../annotation_pipeline/README.zh-CN.md#pool)使用原始测量值。

出现 `target_recovery_failed` 时，核对操作对象名称、遮挡情况和跟踪连续性。保留被拒绝的记录以便诊断。若服务崩溃，检查 `$WORK/services/{da3,grounding,cotracker,sam2,sam3}.log`。在[标注教程](../annotation_pipeline/README.zh-CN.md#plan)中使用已通过的原始编号。

<a id="robots"></a>
## 5. Fractal、DROID 和批处理

**Fractal** 使用 3 Hz 的 `observation.images.image`，Bridge 使用 5 Hz 的 `observation.images.image_0`。处理 Fractal 时，在检查、清单和构建命令中将数据集改成 `fractal`，换用对应的源目录、清单、编号和输出目录。校验时也要使用同一源目录。

**DROID** 需要标定过的多视角深度和手眼标定依据。5 Hz 子集依次取 15 Hz 源视频的第 0、3、6 等帧。请保留轨迹编号映射。使用以下命令查看各类清单与输入格式。

```bash
for tool in build_droid_5hz_subset build_droid_robointer_index \
            build_droid_gt_manifest build_droid_wrist_hand_eye_manifest; do
  python -m "annotator.scripts.$tool" --help
done
```

按 [pipeline_config.py](annotator/configs/pipeline_config.py) 设置 `SPAVLA_DROID_CANDIDATE_MANIFEST`、`SPAVLA_DROID_ROBOINTER_INDEX`、`SPAVLA_ROBOINTER_LMDB`、`SPAVLA_ROBOINTER_SEGMENTATION_MAPPING`、`SPAVLA_ROBOINTER_SEGMENTATION_ROOT`。启动 `serve.py` 时添加 `--droid` 跳过 DA3，再用 `scene_graph.py build droid` 指向 5 Hz 根目录和相应清单。通用检查脚本面向 Bridge 和 Fractal。DROID 请使用原生运行器的评估结果，并保留原始三路视频及已验证的相机绑定供问答使用。

大批量运行时设置 `SPAVLA_BRIDGE_DATASET` 或 `SPAVLA_FRACTAL_DATASET` 以及 `SPAVLA_OBJECT_LIST_PATH`。运行 `python -m annotator.scripts.run_scene_graph_v3_bridge_eval --help` 查看分段和调度参数。每个分段使用独立输出目录。

<a id="tests"></a>
## 6. 运行测试

完成第一步的基础依赖安装后，在 `scene_graph_pipeline/` 运行下方测试，无需下载模型权重。

```bash
python -m pip install pytest
python -m pytest -q annotator/tests
```
