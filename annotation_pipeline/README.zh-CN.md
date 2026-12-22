# ManiSpatial · 空间问答与 LeRobot 导出

[首页](../README.zh-CN.md) · [总教程](../TUTORIAL.zh-CN.md) · [English](README.md) · 简体中文

[本地规划](#plan) · [生成或回放](#answer) · [整理标注](#pool) · [其他机器人](#robots) · [导出](#export) · [测试](#tests)

已有 [ManiSpatial-565K](https://huggingface.co/datasets/binwang02/ManiSpatial-565K) 时可以直接进入[模型训练](../model/README.zh-CN.md#training)。自建标注时，规划器根据原视频、运动、掩码和三维关系提出空间问题。2.1 类将操作指令改写为含空间约束的指令，2.2 类针对场景提问。这里的类别编号与 LeRobot v2.1、v3.0 数据格式相互独立。

<a id="plan"></a>
## 1. 在本地预览一条轨迹

完成[路径配置](../TUTORIAL.zh-CN.md#paths)，沿用[场景图生成](../scene_graph_pipeline/README.zh-CN.md#build)时的 `WORK` 和 `BRIDGE_ROOT`。规划使用 Linux、FFmpeg 和 Python 3.11。导出 LeRobot v3.0 还需要 Python 3.12。在仓库根目录创建下列独立环境。后续使用可跳过创建与安装。

```bash
source ./paths.local.sh
cd "$SPAVLA_ROOT/annotation_pipeline"
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

如果用 `bash run.sh graph` 生成了场景图，把下方路径换成启动器打印的目录。手动分步生成时可以跳过这一步。

```bash
export GRAPH_RUN="/path/to/graph-XXXXXXXX"
```

扁平输入目录下应并列包含 `annotations/` 和 `masks/`。可从场景图输出目录或 ZIP 导入。使用 `--all` 时，已明确拒绝且缺少掩码的轨迹会记录在 `index.json` 中。重复编号或成功轨迹缺少掩码都会终止导入。文件成对的轨迹仍可能被拒绝，请从 `checked.json` 选取成功的原始编号。

```bash
python pipeline.py import-graphs "${GRAPH_RUN:-$WORK}/raw/bridge" "$WORK/graphs/bridge" --all
cat "$WORK/graphs/bridge/index.json"
python pipeline.py plan --config configs/datasets.yaml --episodes bridge:1 \
  --output "$WORK" --tag demo
```

[Bridge 配置](configs/datasets.yaml)读取 `BRIDGE_ROOT` 和 `WORK`。本地规划不调用模型。检查 `$WORK/plan/demo/` 下的 `visual/`、`pipeline/plans/` 和 `pipeline/calls/`。如果候选为空，先核对操作目标和场景图依据，再决定是否发起标注。

<a id="answer"></a>
## 2. 选择一种回答来源

### A. 生成新回答

只有此路径会将提示词和分镜图发送给你配置的接口。通过环境变量设置 `SPATIAL_QA_API_BASE_URL`、`SPATIAL_QA_MODEL`、`SPATIAL_QA_API_KEY`。多模态 Chat Completions 接口需要支持 JSON 对象、`max_completion_tokens` 及配置的推理强度。请勿将密钥写入配置或交付包。

```bash
python pipeline.py annotate --config configs/datasets.yaml --episodes bridge:1 \
  --output "$WORK" --tag demo --workers 1
python pipeline.py pack bridge "$WORK/annotate/demo" "$WORK/bridge.zip"
```

批量运行时将 `--episodes bridge:1` 换成 `--episodes-file refs.txt`，文件每行写一个编号，如 `bridge:1`。复用标签可续跑同一任务。更换输入或模型时使用新标签。添加 `--strict-validation` 可筛选通过语义检查的结果。

### B. 离线回放已有回复

将 `CALL` 指向包含 `reply` 的调用记录。回放时会重新构造输入，核对数据集、轨迹和候选编号顺序，并报告提示词差异。为 `bridge.zip` 选择新的输出路径。

```bash
export CALL=/path/to/episode_000001_spatial_qa_v4.json
python qa/replay.py --config configs/datasets.yaml --call "$CALL" --output "$WORK/replayed"
python pipeline.py pack bridge "$WORK/replayed" "$WORK/bridge.zip"
```

示例中的两条路径都会生成 ZIP，包含 `delivery/annotations/bridge/episode_000001_spatial_qa.json` 和 `delivery/instructions/bridge/episode_000001_spatial_qa_v4.json`。请保留完整指令记录，以便读取未舍入的距离。格式参见[交付结构定义](qa/schemas/spatial_qa_delivery_v1.schema.json)。
<a id="pool"></a>
## 3. 构建标准化标注池

使用新的输出路径。在 Bridge 或 Fractal 的 `--archive` 之后可以传入一个或多个 ZIP。请根据上游几何数据的生成方式选择距离模式。导入器会核对任务、源路径、相机、帧编号和轨迹长度。

| 几何数据来源 | 模式 | 处理方式 |
| --- | --- | --- |
| Bridge 或 Fractal 的 DA3 原始距离 | `raw-da3` | 用原始测量值更新距离问答及选项，并保留原始问答池。 |
| 已完成公制标定的距离 | `calibrated` | 保留提交的数值。 |

对于 Bridge 和 Fractal，`raw-da3` 对标有 `metric.verified = false` 的距离执行一次焦距校正。已校验的测量值和机器人动作保持不变。更换相机时先核对相机内参。

```bash
python pipeline.py pool bridge --root "$BRIDGE_ROOT" --archive "$WORK/bridge.zip" \
  --distance-mode raw-da3 --output "$WORK/pools/bridge"
```

<a id="robots"></a>
## 4. 可选的 Fractal 和 DROID 数据

仅处理 Bridge 时直接进入[导出](#export)。多数据集规划使用 [three_datasets.yaml](configs/three_datasets.yaml)，导出使用 [three_sources.json](configs/three_sources.json)。建议复制一份配置，移除未使用的条目，并在当前环境中设置所有引用的路径。

| 输入 | 所需变量与约定 |
| --- | --- |
| Fractal | `FRACTAL_ROOT`、`$WORK/graphs/fractal` 及相机 `observation.images.image` |
| DROID 问答规划 | `DROID_15HZ` 对应三路原始视频，还需 `DROID_GRAPHS`、`DROID_MAP` 及含已验证左右相机绑定的 `DROID_SIDES` |
| DROID 标注整理 | `DROID_5HZ` 中应有 `meta/source_episode_map.jsonl`。检查 3 比 1 的帧映射并复查被隔离的源编号。 |

```bash
python pipeline.py pool fractal --root "$FRACTAL_ROOT" --archive "$WORK"/fractal-parts/*.zip \
  --distance-mode raw-da3 --output "$WORK/pools/fractal"
python pipeline.py pool droid --root "$DROID_5HZ" --archive "$WORK/droid.zip" \
  --output "$WORK/pools/droid"
```

**可选的 Fractal 问答。** [三源配置](configs/three_sources.json)默认读取三个空间问答池。565,305 条问答中还包括 5,687 条 Fractal 动作决策问答。已有对应标注包时，用以下命令导入，导出和校验时选择 [three_sources_with_actions.json](configs/three_sources_with_actions.json)。

```bash
python pipeline.py pool fractal_sol --root "$FRACTAL_ROOT" --archive "$WORK/fractal-sol.zip" \
  --output "$WORK/pools/fractal_sol"
```

<a id="export"></a>
## 5. 导出并校验两种 LeRobot 格式

在 `annotation_pipeline/` 内保持标注环境激活。两个加载器分别安装在独立环境中，导出脚本通过绝对路径调用它们。[sources.json](configs/sources.json) 将 `BRIDGE_ROOT` 与 `$WORK/pools/bridge` 配对。配置内相对路径以该配置所在目录为基准。原始动作和状态应已满足训练约定。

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

上例每种机器人最多导出 3 条轨迹。全量导出时去掉 `--limit 3` 并使用新目录。导出含 Fractal 动作决策问答的完整数据集时，使用 `--sources configs/three_sources_with_actions.json --expected-qa 565305`。

导出脚本先构建 v2.1，再转换为 v3.0。脚本用对应的加载器分别校验两个版本，比对通过后写入 `VALIDATED`。`build/` 保存本地源路径和校验报告。`v3.0/` 和 `v2.1/` 均可用于[训练](../model/README.zh-CN.md#training)。

比对三源数据与原始标注时，使用与导出时相同的配置。下例使用默认的三个空间问答池。

```bash
python export/check_annotations.py --sources configs/three_sources.json \
  --release "$WORK/full-release/v3.0"
```

<a id="tests"></a>
## 6. 运行本地测试

```bash
python -m pip install pytest
python -m pytest -q tests
(cd qa && python -m pytest -q tests)
```

缺少数据时，部分集成测试会跳过。要启用这些测试，将 `SPATIAL_QA_V4_BRIDGE_RELEASE` 和 `SPATIAL_QA_V4_FRACTAL_RELEASE` 指向完整的扁平场景图目录，将 `SPATIAL_QA_V4_BRIDGE_VIDEO_ROOT` 和 `SPATIAL_QA_V4_FRACTAL_VIDEO_ROOT` 指向对应的 `videos/` 目录。
