# GPU 服务依赖

[场景图](../README.zh-CN.md#services) · [English](README.md) · 简体中文

先创建[场景图环境](../README.zh-CN.md#inspect)并下载[五组权重](../README.zh-CN.md#services)。本教程使用支持 CUDA 的 Python 3.11 环境、Git 和可写的 `DEPS` 目录。请选择与驱动兼容的 CUDA 安装源。两个补丁分别保留公制深度标记、延迟导入 DA3 可选依赖，并确保仅向 SAM 3.1 会话传递受支持的参数。

在已激活的环境中进入 `scene_graph_pipeline/` 执行下方命令。使用全新的源码目录，每个补丁只应用一次。

```bash
source ../paths.local.sh
source .venv/bin/activate
mkdir -p "${DEPS:?Set DEPS in paths.local.sh}"
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git "$DEPS/da3"
git -C "$DEPS/da3" checkout --detach af72826b9462f0d85e05940d81bb69f1c4847f93
git -C "$DEPS/da3" apply "$PWD/patches/da3-metric.patch"
git clone https://github.com/facebookresearch/sam3.git "$DEPS/sam3"
git -C "$DEPS/sam3" checkout --detach 8f0b7f4d4e7eda2ed606ebde6702c93359ad01da
git -C "$DEPS/sam3" apply "$PWD/patches/sam31-session.patch"
git clone https://github.com/IDEA-Research/Grounded-SAM-2.git "$DEPS/sam2"
git -C "$DEPS/sam2" checkout --detach b7a9c29f196edff0eb54dbe14588d7ae5e3dde28
git clone https://github.com/facebookresearch/co-tracker.git "$DEPS/cotracker"
git -C "$DEPS/cotracker" checkout --detach 82e02e8029753ad4ef13cf06be7f4fc5facdda4d

python -m pip install -r requirements.txt \
  transformers==4.46.3 huggingface-hub==0.35.3 timm==1.0.22 einops==0.8.1 \
  hydra-core==1.3.2 ftfy==6.1.1 iopath==0.1.10 pycocotools==2.0.11 \
  addict==2.4.0 omegaconf safetensors 'setuptools<81' matplotlib
export PYTHONPATH="$DEPS/da3/src:$DEPS/cotracker:$DEPS/sam2:$DEPS/sam3:${PYTHONPATH:-}"
python serve.py --weights "$WEIGHTS" --check
```

检查通过后，五个适配器都会打印 `imports and arguments OK`。这一步还未加载权重。新终端需要重新执行[启动服务部分](../README.zh-CN.md#services)的 `PYTHONPATH` 设置。补丁应用失败时，将 `git rev-parse HEAD` 与指定版本比对，并检查补丁是否已经应用。请遵守各上游项目的许可及模型使用条款。
