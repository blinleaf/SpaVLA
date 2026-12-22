# Copy to paths.local.sh beside this file. Use absolute paths. No credentials.
# 复制为同目录的 paths.local.sh。使用绝对路径，请勿填写密钥。
export SPAVLA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export WORK="$HOME/spavla-work/run-01"
export DEPS="$HOME/spavla-deps"
export FT="$SPAVLA_ROOT/model/Qwen3-VL/qwen-vl-finetune"

# Model and training data / 模型与训练数据
# Optional interpreter overrides / 如需固定 Python 环境，可填写以下绝对路径
# export SPAVLA_PYTHON="$HOME/miniconda3/envs/spavla/bin/python"
# export GRAPH_PYTHON="$SPAVLA_ROOT/scene_graph_pipeline/.venv/bin/python"
export ASSETS="$HOME/spavla-assets"
export SPAVLA_MODEL_PATH="$ASSETS/SpaVLA-6B"
# export SPAVLA_CHECKPOINT="/path/to/trained"  # optional fine-tuned weights / 可选的微调权重
export MANI="$ASSETS/ManiSpatial-565K/v3.0"
export RGB=""  # optional local image / 可选的本地图片

# Source recordings and scene graph services / 原始轨迹与场景图服务
export BRIDGE_ROOT="$WORK/bridge-example"
export WEIGHTS="$ASSETS/graph-weights"
export EPISODES="1"
export OBJECTS="$SPAVLA_ROOT/scene_graph_pipeline/examples/bridge.json"

# SimplerEnv-Spatial / 仿真评测
export SIMPLER_ROOT="$DEPS/SimplerEnv-Spatial"
export SIMPLER_PYTHON="$SIMPLER_ROOT/.venv/bin/python"
