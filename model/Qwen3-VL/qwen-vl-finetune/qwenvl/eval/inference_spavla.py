"""Load a full policy with python -m qwenvl.eval.inference_spavla --checkpoint DIR."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
import transformers
import transformers.modeling_rope_utils
from peft import LoraConfig, TaskType, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoProcessor

# Rope compatibility patch
if 'default' not in transformers.modeling_rope_utils.ROPE_INIT_FUNCTIONS:
    def _compute_default_rope_parameters(config, device=None, **kwargs):
        base = config.rope_theta if hasattr(config, 'rope_theta') else 10000.0
        if hasattr(config, 'rope_parameters') and config.rope_parameters is not None:
            base = config.rope_parameters.get('rope_theta', base)
        elif hasattr(config, 'rope_scaling') and config.rope_scaling is not None:
            base = config.rope_scaling.get('rope_theta', base)
        partial_rotary_factor = getattr(config, 'partial_rotary_factor', 1.0)
        head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float().to(device) / dim))
        return inv_freq, 1.0
    transformers.modeling_rope_utils.ROPE_INIT_FUNCTIONS['default'] = _compute_default_rope_parameters

from qwenvl.model.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration
from qwenvl.model.action_expert import ActionExpertConfig, FlowMatchingWithExpert
from qwenvl.model.action_dimensions import (
    ActionStateDimensionContract,
    resolve_action_state_dimensions,
    validate_checkpoint_action_state_dimensions,
)


DEFAULT_AE_CFG = str(
    Path(__file__).resolve().parents[2]
    / "configs/action_expert.yaml"
)


def _find_training_action_contract(stage3_ckpt: str) -> dict | None:
    checkpoint = Path(stage3_ckpt).expanduser().resolve()
    candidates = [checkpoint / "run_manifest.json"]
    # Trainer writes one manifest next to its checkpoint-N directories.
    if checkpoint.name.startswith("checkpoint-"):
        candidates.append(checkpoint.parent / "run_manifest.json")
    manifest_path = next((path for path in candidates if path.is_file()), None)
    if manifest_path is None:
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    action_contract = manifest.get("action_contract")
    if not isinstance(action_contract, dict):
        raise ValueError(
            f"Training manifest {manifest_path} has no action_contract object"
        )
    return action_contract


def _uses_text_lora(checkpoint: Path, contract: dict | None) -> bool:
    """Honor explicit training metadata and inspect older weights without loading tensors."""
    text = (contract or {}).get("lora") or {}
    if "enabled" in text:
        return bool(text["enabled"])
    with safe_open(str(checkpoint), framework="pt", device="cpu") as weights:
        return any(
            key.startswith("vlm.") and ".visual." not in key
            and (".lora_A." in key or ".lora_B." in key)
            for key in weights.keys()
        )


def _resolve_inference_dimensions(
    action_yaml: dict,
    training_action_contract: dict | None,
) -> ActionStateDimensionContract:
    action_dim = int(action_yaml.get("action_dim", 7))
    state_dim = int(action_yaml.get("state_dim", 8))
    if training_action_contract is None:
        configured_max_action_dim = int(
            action_yaml.get("max_action_dim", action_dim)
        )
        configured_max_state_dim = int(
            action_yaml.get("max_state_dim", state_dim)
        )
        # A checkpoint without a manifest predates the explicit switch. Keep
        # the architecture declared by its action YAML.
        use_padding = (
            configured_max_action_dim != action_dim
            or configured_max_state_dim != state_dim
        )
    else:
        recorded_action_dim = int(
            training_action_contract.get("action_dim", action_dim)
        )
        recorded_state_dim = int(
            training_action_contract.get("state_dim", state_dim)
        )
        if recorded_action_dim != action_dim or recorded_state_dim != state_dim:
            raise ValueError(
                "Training manifest robot dimensions do not match the action "
                "YAML: "
                f"manifest=({recorded_action_dim}, {recorded_state_dim}), "
                f"yaml=({action_dim}, {state_dim})"
            )
        configured_max_action_dim = int(
            training_action_contract["max_action_dim"]
        )
        configured_max_state_dim = int(
            training_action_contract["max_state_dim"]
        )
        use_padding = bool(
            training_action_contract.get(
                "use_action_state_padding",
                configured_max_action_dim != action_dim
                or configured_max_state_dim != state_dim,
            )
        )

    resolved = resolve_action_state_dimensions(
        action_dim=action_dim,
        state_dim=state_dim,
        configured_max_action_dim=configured_max_action_dim,
        configured_max_state_dim=configured_max_state_dim,
        use_padding=use_padding,
    )
    if training_action_contract is not None and (
        resolved.max_action_dim != configured_max_action_dim
        or resolved.max_state_dim != configured_max_state_dim
    ):
        raise ValueError(
            "Training manifest has an inconsistent action/state padding contract"
        )
    return resolved


def validate_stage3_state_dict(
    state_dict: dict,
    action_config: ActionExpertConfig,
    require_lora: bool = True,
) -> None:
    """Reject checkpoints that cannot represent the configured action model."""
    keys = tuple(state_dict.keys())
    required_prefixes = [
        "action_in_proj.",
        "action_out_proj.",
        "state_proj.",
        "time_embed_mlp.",
        "action_time_mlp_in.",
        "action_time_mlp_out.",
    ]
    if action_config.action_head_type == "lingbot":
        required_prefixes.append("action_expert_layers.")
    elif action_config.action_head_type == "gr00t":
        required_prefixes.append("dit_blocks.")
    elif action_config.action_head_type == "vla_adapter":
        required_prefixes.append("action_queries")
    if action_config.enable_dino:
        required_prefixes.append("dino_encoder.")

    absent = [
        prefix
        for prefix in required_prefixes
        if not any(key.startswith(prefix) for key in keys)
    ]
    if absent:
        raise ValueError(
            "Stage-3 checkpoint is missing required trained parameter groups: "
            f"{absent}"
        )
    if require_lora and not any("lora_" in key for key in keys):
        raise ValueError(
            "Stage-3 checkpoint contains no VLM LoRA parameters; the Bridge "
            "inference architecture expects the Stage-3 LoRA delta"
        )


def load_spavla_model(
    checkpoint: str,
    config_dir: str | None = None,
    ae_cfg_path: str = DEFAULT_AE_CFG,
    training_action_contract: dict | None = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[FlowMatchingWithExpert, AutoProcessor]:
    """Load a policy, optionally reusing the released configs for fine-tuned weights."""
    policy = Path(checkpoint).expanduser()
    root = Path(config_dir).expanduser() if config_dir else policy
    ckpt_file = policy / "model.safetensors"
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Missing SpaVLA weights: {ckpt_file}")
    if training_action_contract is None:
        training_action_contract = _find_training_action_contract(str(policy))
    text_lora_enabled = _uses_text_lora(ckpt_file, training_action_contract)

    from qwenvl.model.policy_checkpoint import build_policy_vlm

    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    vlm = build_policy_vlm(Qwen3VLForConditionalGeneration, root, dtype, "flash_attention_2")

    with open(ae_cfg_path) as f:
        ae = yaml.safe_load(f)
    horizon = (training_action_contract or {}).get("n_action_steps")
    if horizon is not None and int(horizon) != int(ae["n_action_steps"]):
        raise ValueError("Stage 3 action horizon does not match the action expert YAML")
    dimension_contract = _resolve_inference_dimensions(
        ae, training_action_contract
    )
    print(
        "[SpaVLA] Action/state feature dimensions: "
        f"padding={'on' if dimension_contract.use_padding else 'off'}, "
        f"action={dimension_contract.action_dim}->"
        f"{dimension_contract.max_action_dim}, "
        f"state={dimension_contract.state_dim}->"
        f"{dimension_contract.max_state_dim}"
    )
    tc = vlm.config.text_config
    action_config = ActionExpertConfig(
        action_head_type=ae.get("action_head_type", "lingbot"),
        hidden_size=ae["hidden_size"],
        intermediate_size=ae["intermediate_size"],
        num_attention_heads=tc.num_attention_heads,
        num_key_value_heads=tc.num_key_value_heads,
        head_dim=getattr(tc, "head_dim", tc.hidden_size // tc.num_attention_heads),
        num_layers=tc.num_hidden_layers,
        max_action_dim=dimension_contract.max_action_dim,
        max_state_dim=dimension_contract.max_state_dim,
        n_action_steps=ae["n_action_steps"],
        flow_loss_weight=ae["flow_loss_weight"],
        lm_loss_weight=ae.get("lm_loss_weight", 1.0),
        use_ki=ae.get("use_ki", True),
        enable_dino=ae["enable_dino"],
        dino_model_name=str(root / "dino_config.json"),
        num_scene_tokens=ae["num_scene_tokens"],
        scene_resampler_depth=ae["scene_resampler_depth"],
        scene_resampler_heads=ae["scene_resampler_heads"],
        dino_scene_micro_batch_size=int(
            (training_action_contract or {}).get(
                "dino_scene_micro_batch_size",
                ae.get("dino_scene_micro_batch_size", 1),
            )
        ),
    )
    flow_model = FlowMatchingWithExpert(vlm, action_config)

    # Recreate the adapters used by this policy.
    text_lora_contract = (training_action_contract or {}).get("lora") or {}
    vision_lora_contract = (
        (training_action_contract or {}).get("vision_lora") or {}
    )
    vision_lora_enabled = bool(
        vision_lora_contract.get("enabled", False)
    )

    if vision_lora_enabled:
        from qwenvl.model.vggt_cross_attention import inject_vit_lora

        vision_stats = inject_vit_lora(
            flow_model.vlm.model.visual,
            num_layers=int(vision_lora_contract["layers"]),
            r=int(vision_lora_contract["r"]),
            alpha=int(vision_lora_contract["alpha"]),
            target_scope=str(
                vision_lora_contract.get("target_scope", "attention")
            ),
        )
        print(f"[SpaVLA] Recreated QwenViT LoRA: {vision_stats}")

    if text_lora_enabled:
        lora_config = LoraConfig(
            r=int(text_lora_contract.get("r", 128)),
            lora_alpha=int(text_lora_contract.get("alpha", 256)),
            lora_dropout=float(
                text_lora_contract.get("dropout", 0.05) or 0.0
            ),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            exclude_modules=".*visual.*",
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        flow_model.vlm = get_peft_model(flow_model.vlm, lora_config)
        print(
            "[SpaVLA] Recreated text LoRA: "
            f"r={lora_config.r}, alpha={lora_config.lora_alpha}"
        )

    # Load trained weights from checkpoint
    sd = load_file(str(ckpt_file))

    validate_stage3_state_dict(
        sd,
        action_config,
        require_lora=text_lora_enabled or vision_lora_enabled,
    )
    validate_checkpoint_action_state_dimensions(
        sd,
        max_action_dim=action_config.max_action_dim,
        max_state_dim=action_config.max_state_dim,
        checkpoint_path=str(policy),
    )
    flow_model.load_state_dict(sd, strict=True)
    del sd

    flow_model.to(device=device, dtype=dtype).eval()
    return flow_model, processor


def main():
    p = argparse.ArgumentParser(description="SpaVLA Inference")
    p.add_argument("--checkpoint", required=True, help="SpaVLA model directory")
    p.add_argument("--config-dir", help="Released model directory for a fine-tuned policy")
    p.add_argument("--ae_config", default=DEFAULT_AE_CFG, help="Action expert config YAML")
    p.add_argument("--dataset_path", default=None, help="Path to LIBERO dataset for loss verification")
    p.add_argument("--num_samples", type=int, default=10, help="Number of samples for loss check")
    args = p.parse_args()

    print("Loading model...")
    flow_model, processor = load_spavla_model(
        checkpoint=args.checkpoint,
        config_dir=args.config_dir,
        ae_cfg_path=args.ae_config,
    )
    print("Model loaded successfully.")

    # Optional: verify loss on dataset
    if args.dataset_path:
        from qwenvl.data.data_processor import DataCollatorForSupervisedDataset
        from qwenvl.data.lerobot.adapter import LeRobotSpaVLADataset
        from qwenvl.data.lerobot.config import make_data_config_from_yaml
        from qwenvl.data.lerobot.datasets import LeRobotSingleDataset
        from qwenvl.data.lerobot.embodiment_tags import EmbodimentTag

        cfg = {
            "video_keys": ["video.observation.images.image", "video.observation.images.wrist_image"],
            "state_keys": ["state.x", "state.y", "state.z", "state.roll", "state.pitch", "state.yaw", "state.pad", "state.gripper"],
            "action_keys": ["action.x", "action.y", "action.z", "action.roll", "action.pitch", "action.yaw", "action.gripper"],
            "language_keys": ["annotation.human.action.task_description"],
            "normalization_modes": {f"action.{k}": "min_max" for k in ("x", "y", "z", "roll", "pitch", "yaw", "gripper")},
        }
        dc = make_data_config_from_yaml(cfg)
        dc.action_indices = list(range(8))
        dc.state_indices = [0]
        inner = LeRobotSingleDataset(
            dataset_path=Path(args.dataset_path),
            modality_configs=dc.modality_config(),
            embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
            video_backend="pyav",
            transforms=dc.transform(),
            data_cfg={"lerobot_version": "v2.0", "action_mode": "abs", "include_state": True},
        )

        class _DA:
            min_pixels = 784
            max_pixels = 200704
            model_type = "qwen3vl"
            data_packing = False
            data_flatten = False

        adapter = LeRobotSpaVLADataset(
            inner,
            processor,
            _DA(),
            True,
            flow_model.action_config.max_action_dim,
            flow_model.action_config.max_state_dim,
            flow_model.action_config.n_action_steps,
            "{lang}",
        )
        collator = DataCollatorForSupervisedDataset(processor.tokenizer)

        losses = []
        print(f"\nVerifying flow_loss on {args.num_samples} samples...")
        for i in range(min(args.num_samples, len(adapter))):
            s = adapter[i]
            batch = collator([s])
            batch = {
                k: (v.cuda().to(torch.bfloat16) if torch.is_tensor(v) and k in ("pixel_values", "vggt_images", "actions", "robot_state", "dof_mask")
                    else (v.cuda() if torch.is_tensor(v) else v))
                for k, v in batch.items() if v is not None
            }
            with torch.no_grad():
                r = flow_model.forward(**batch)
            losses.append(r["flow_loss"].item())

        losses = np.array(losses)
        print(f"  mean flow_loss = {losses.mean():.4f}")
        print(f"  std  = {losses.std():.4f}")
        print(f"  min  = {losses.min():.4f}, max = {losses.max():.4f}")


if __name__ == "__main__":
    main()
