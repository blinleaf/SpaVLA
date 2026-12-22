#!/usr/bin/env bash
# Fine-tune SpaVLA using the dataset configuration from prepare_manispatial.py.
set -euo pipefail

FINETUNE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
REPO_ROOT="$(cd -- "${FINETUNE_DIR}/../.." && pwd -P)"
: "${SPAVLA_MODEL_PATH:?Set SPAVLA_MODEL_PATH to the SpaVLA-6B directory}"
: "${DATA_CONFIG:?Set DATA_CONFIG to the generated train.yaml}"
export SPAVLA_DINO_MODEL_PATH="$SPAVLA_MODEL_PATH/dino_config.json"
ACTION_CONFIG="${ACTION_CONFIG:-${FINETUNE_DIR}/configs/action_expert.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/spavla_stage3}"
export PYTHONPATH="${FINETUNE_DIR}:${REPO_ROOT}/Qwen3-VL/qwen-vl-utils/src:${PYTHONPATH:-}"

# Keep user paths relative to the shell that started this script.
if [[ "${SMOKE_TEST:-0}" == 1 ]]; then
  launcher=(python)
  runtime=(--max_steps 1 --per_device_train_batch_size 1 --gradient_accumulation_steps 1
           --dataloader_num_workers 0 --logging_steps 1 --save_strategy no --skip_final_save True
           --warmup_ratio 0 --report_to none)
else
  launcher=(torchrun --nproc_per_node="${NPROC_PER_NODE:-8}")
  runtime=(--deepspeed "${FINETUNE_DIR}/scripts/zero2.json"
           --per_device_train_batch_size 8 --gradient_accumulation_steps 2
           --dataloader_num_workers 4 --logging_steps 10 --save_strategy steps --save_steps 1000
           --warmup_ratio 0.01 --report_to none)
fi

"${launcher[@]}" "${FINETUNE_DIR}/qwenvl/train/train_qwen.py" \
  --model_name_or_path "${SPAVLA_MODEL_PATH}" \
  --vggt_model_path "${SPAVLA_MODEL_PATH}/vggt_config.json" \
  --tune_action_expert True \
  --use_action_state_padding True \
  --action_expert_config "${ACTION_CONFIG}" \
  --lerobot_data_config "${DATA_CONFIG}" \
  --strict_sample_contract True --group_by_length True --remove_unused_columns False \
  --tune_mm_llm True --tune_mm_vision True --tune_mm_mlp True \
  --bf16 True --gradient_checkpointing True \
  --output_dir "${OUTPUT_DIR}" \
  --learning_rate 5e-5 --llm_lr_scale 0.2 --vision_lr_scale 0.1 \
  --weight_decay 0.01 --adam_beta2 0.95 \
  --lr_scheduler_type cosine --model_max_length 4096 \
  "${runtime[@]}" "$@"
