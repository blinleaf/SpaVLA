#!/usr/bin/env bash
# SpaVLA launchers. Run from the release root after installing the relevant environment.
set -eo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$root"
die() { printf 'SpaVLA: %s\n' "$*" >&2; exit 1; }
usage() {
  cat <<'HELP'
bash run.sh demo [--image FILE --instruction TEXT]   Predict from Fractal or a supplied image
bash run.sh serve                                    Keep a local spatial server running
bash run.sh train-smoke                              One optimizer step on Fractal
bash run.sh train [TRAINER_ARGS...]                   Train on Bridge, Fractal and DROID
bash run.sh graph                                    Build and check a Bridge scene graph
bash run.sh eval-smoke                               Check 20 tasks, two steps each
bash run.sh eval-60                                  One episode per task and seed
bash run.sh eval                                     Full SimplerEnv-Spatial benchmark
bash run.sh score DIRECTORY                           Score a complete run
Use paths.local.sh to override paths.example.sh. See TUTORIAL.md for dependencies.
HELP
}
task="${1:-help}"
shift || true
case "$task" in
  -h|--help|help) usage; exit 0 ;;
  demo|train) ;;
  serve|graph|train-smoke|eval|eval-smoke|eval-60) [[ $# == 0 ]] || die "Unexpected arguments to $task" ;;
  score) [[ $# == 1 && -d "$1" ]] || die "Expected a run directory" ;;
  *) usage >&2; exit 2 ;;
esac
config="${SPAVLA_CONFIG:-paths.local.sh}"
if [[ ! -e "$config" && -z "${SPAVLA_CONFIG:-}" ]]; then config=paths.example.sh; fi
[[ -r "$config" ]] || die "Cannot read $config"
source "$config"
set -u
require() { [[ -e "$1" ]] || die "Missing $1. Check $config and TUTORIAL.md."; }
bench="${SIMPLER_ROOT:-$DEPS/SimplerEnv-Spatial}"
if [[ "$task" == score ]]; then
  require "$root/model/evaluation/score_simplerenv_spatial.py"
  exec python3 "$root/model/evaluation/score_simplerenv_spatial.py" "$1" --json "$1/summary.json"
fi

mkdir -p "$WORK"
run="$(mktemp -d "$WORK/$task-XXXXXXXX")"
echo "Run directory: $run" >&2
pid=
stop_server() {
  if [[ -n "$pid" ]]; then
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  fi
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
start_server() {
  local ready="$1" timeout="$2"
  shift 2
  echo "Starting local services. Log: $run/server.log" >&2
  "$@" > "$run/server.log" 2>&1 &
  pid=$!
  local until=$((SECONDS + timeout))
  until grep -Fq "$ready" "$run/server.log"; do
    if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= until )); then
      tail -n 25 "$run/server.log" >&2
      die "Service failed to start. See $run/server.log"
    fi
    sleep 1
  done
  echo "$ready" >&2
}

if [[ "$task" == graph ]]; then
  cd "$root/scene_graph_pipeline"
  graph_py="${GRAPH_PYTHON:-$PWD/.venv/bin/python}"
  require "$graph_py"
  if [[ "$EPISODES" == 1 && "$BRIDGE_ROOT" == "$WORK/bridge-example" && ! -e "$BRIDGE_ROOT" ]]; then
    "$graph_py" examples/prepare_bridge.py "$MANI/ManiSpatial-565K-bridge" "$BRIDGE_ROOT"
  fi
  require "$BRIDGE_ROOT/meta/info.json"
  require "$OBJECTS"
  require "$WEIGHTS"
  export PYTHONPATH="$DEPS/da3/src:$DEPS/cotracker:$DEPS/sam2:$DEPS/sam3:${PYTHONPATH:-}"
  export SPAVLA_OUTPUT_ROOT="$run/logs"
  inputs=(bridge --root "$BRIDGE_ROOT" --episodes "$EPISODES" --objects "$OBJECTS")
  "$graph_py" scene_graph.py inspect "${inputs[@]}"
  start_server "All services ready" 3100 "$graph_py" -u serve.py --weights "$WEIGHTS" --logs "$run/services"
  "$graph_py" scene_graph.py build "${inputs[@]}" --workers 2 --output "$run/raw/bridge"
  "$graph_py" check_graphs.py --graphs "$run/raw/bridge" --root "$BRIDGE_ROOT" \
    --episodes "$EPISODES" --require-all --report "$run/checked.json"
  echo "Report: $run/checked.json"
  exit 0
fi

cd "$root/model"
checkpoint="${SPAVLA_CHECKPOINT:-$SPAVLA_MODEL_PATH}"
for file in config.json tokenizer.json preprocessor_config.json generation_config.json vggt_config.json dino_config.json; do
  require "$SPAVLA_MODEL_PATH/$file"
done
if [[ "$task" == train* ]]; then
  require "$SPAVLA_MODEL_PATH/model.safetensors"
else
  require "$checkpoint/model.safetensors"
fi
py="${SPAVLA_PYTHON:-$(command -v python || true)}"
require "$py"
export PATH="$(dirname "$py"):$PATH"
# Load the geometry modules from a temporary Transformers copy.
sync="$(mktemp -d "${TMPDIR:-/tmp}/spavla-imports-XXXXXXXX")"
cleanup() { stop_server; rm -rf -- "$sync"; }
trap cleanup EXIT
"$py" - "$sync" <<'PY'
import importlib.metadata, pathlib, shutil, sys
try:
    package = importlib.metadata.distribution("transformers")
except importlib.metadata.PackageNotFoundError:
    sys.exit("Activate the SpaVLA model environment. See model/README.md.")
if package.version != "5.0.0":
    sys.exit("Expected transformers==5.0.0. Activate the SpaVLA model environment.")
target = pathlib.Path(sys.argv[1]) / "transformers"
shutil.copytree(package.locate_file("transformers"), target, ignore=shutil.ignore_patterns("__pycache__"))
for src in pathlib.Path("transformer_sync").glob("*.py"):
    shutil.copy2(src, target / "models/qwen3_vl" / src.name)
PY
model_imports="$sync:$FT:$PWD/Qwen3-VL/qwen-vl-utils/src:$DEPS/vggt:${PYTHONPATH:-}"

if [[ "$task" == train* ]]; then
  export PYTHONPATH="$model_imports"
  robots=(bridge fractal droid)
  if [[ "$task" == train-smoke ]]; then
    robots=(fractal)
    export SMOKE_TEST=1
  else
    export SMOKE_TEST=0
  fi
  "$py" "$FT/scripts/prepare_manispatial.py" --source "$MANI" \
    --robots "${robots[@]}" --output "$run/data"
  export DATA_CONFIG="$run/data/train.yaml" OUTPUT_DIR="$run/trained"
  bash "$FT/scripts/train_stage3_spavla.sh" "$@"
  if [[ "$task" == train-smoke ]]; then
    "$py" - "$OUTPUT_DIR/trainer_state.json" <<'PY'
import json, math, sys
with open(sys.argv[1]) as file:
    state = json.load(file)
row = next(r for r in state["log_history"] if "loss" in r)
if state["global_step"] != 1 or not all(math.isfinite(row[k]) for k in ("loss", "grad_norm")):
    sys.exit("Expected one optimizer step and finite loss and gradient norm.")
print("Step 1 complete.", {k: row[k] for k in ("loss","grad_norm","lm_loss","flow_loss") if k in row})
PY
  fi
  exit 0
fi

if [[ "$task" == demo ]]; then
  image="${RGB:-}"
  instruction="Pick the object from the white bowl."
  while (( $# )); do
    case "$1" in
      --image) image="${2:?Missing image path}" ;;
      --instruction) instruction="${2:?Missing instruction}" ;;
      *) die "Unknown demo argument: $1" ;;
    esac
    shift 2
  done
  if [[ -n "$image" ]]; then
    if [[ "$image" != /* ]]; then image="$root/$image"; fi
    require "$image"
  else
    image="$PWD/examples/fractal.png"
    require "$image"
  fi
  echo "Image: $image" >&2
  echo "Instruction: $instruction" >&2
fi

if [[ "$task" == eval* ]]; then
  require "$SIMPLER_PYTHON"
  require "$root/model/evaluation/score_simplerenv_spatial.py"
  require "$bench/configs/simplerenv_spatial/google20_seed20260810.yaml"
  export MS2_REAL2SIM_ASSET_DIR="${MS2_REAL2SIM_ASSET_DIR:-$bench/ManiSkill2_real2sim/data}"
  require "$MS2_REAL2SIM_ASSET_DIR/custom"
  require "$MS2_REAL2SIM_ASSET_DIR/hab2_bench_assets"
  "$SIMPLER_PYTHON" "$root/model/evaluation/prepare_assets.py" "$MS2_REAL2SIM_ASSET_DIR"
fi

server=(env PYTHONPATH="$model_imports" "$py" -u -m qwenvl.eval.spavla_server
  --checkpoint "$checkpoint" --config-dir "$SPAVLA_MODEL_PATH" \
  --stats stats/google_robot_bf16.npz --answer-mode first_frame_fixed
  --execution-steps 4 --host 127.0.0.1 --port 5556)
if [[ "$task" == serve ]]; then
  "${server[@]}"
  exit 0
fi
start_server "Listening on 127.0.0.1:5556" 900 "${server[@]}"
if [[ "$task" == demo ]]; then
  PYTHONPATH="$model_imports" "$py" examples/predict_image.py \
    --image "$image" --instruction "$instruction" --seed 20260810 | tee "$run/prediction.json"
  echo "Prediction: $run/prediction.json" >&2
  exit 0
fi

cd "$bench"
export PYTHONPATH="$bench:$bench/ManiSkill2_real2sim:$FT:${PYTHONPATH:-}"
seeds=(20260810 20260922 20261022)
limit=()
score_flags=()
case "$task" in
  eval-smoke) seeds=(20260810); limit=(--max-episodes 1 --max-steps 2) ;;
  eval-60) limit=(--max-episodes 1); score_flags=(--allow-incomplete) ;;
esac
for seed in "${seeds[@]}"; do
  "$SIMPLER_PYTHON" "$root/model/evaluation/eval_simplerenv_spatial.py" \
    --config "configs/simplerenv_spatial/google20_seed$seed.yaml" \
    --policy spavla_policy:SpatialPolicy \
    --out-dir "$run/seed-$seed" "${limit[@]}"
done
if [[ "$task" == eval-smoke ]]; then
  "$SIMPLER_PYTHON" - "$run" <<'PY'
import json, sys
from pathlib import Path
files = list(Path(sys.argv[1]).glob("seed-*/*_aggregate.json"))
if len(files) != 20:
    sys.exit(f"Expected 20 task reports, found {len(files)}.")
for path in files:
    data = json.loads(path.read_text())
    episodes = [e for t in data["tasks"] for e in t["episodes"]]
    if len(episodes) != 1 or episodes[0].get("failure_reason"):
        sys.exit(f"Check {path} for rollout errors.")
print("20 tasks checked. Success rates require full-length episodes.")
PY
else
  "$SIMPLER_PYTHON" "$root/model/evaluation/score_simplerenv_spatial.py" "$run"/seed-* \
    "${score_flags[@]}" --json "$run/summary.json"
  echo "Scores: $run/summary.json"
fi
