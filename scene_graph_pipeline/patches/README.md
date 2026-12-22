# GPU service dependencies

[Scene graphs](../README.md#services) · English · [简体中文](README.zh-CN.md)

Create the [scene graph environment](../README.md#inspect) and download the [five models](../README.md#services) first. This guide assumes Python 3.11 with CUDA support, Git and a writable `DEPS` directory. Use an appropriate CUDA wheel index for your driver. The two patches preserve the metric depth flag, defer optional DA3 imports and pass only supported arguments to SAM 3.1 sessions.

Run the following from `scene_graph_pipeline/` in the active environment. Use fresh checkouts and apply each patch only once.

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

The check prints `imports and arguments OK` for all five adapters. It does not load weights. In a new terminal, repeat the `PYTHONPATH` export in [the service instructions](../README.md#services). If a patch fails, compare `git rev-parse HEAD` to the pinned revision and check whether the patch was already applied. Follow each upstream project's license and model access terms.
