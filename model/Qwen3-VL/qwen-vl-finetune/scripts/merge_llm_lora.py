"""Merge LLM LoRA adapter into base model and save a full-weight checkpoint."""

import argparse
import shutil
import sys
import torch
from pathlib import Path

# Ensure qwenvl is importable (needed by modified Qwen3VL model __init__)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from peft import PeftModel
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True,
                        help="Path to base model (stage1_connector)")
    parser.add_argument("--adapter_path", type=str, required=True,
                        help="Path to PEFT adapter checkpoint (e.g. checkpoint-12000)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output path for merged model")
    parser.add_argument("--vit_lora_r", type=int, default=32,
                        help="ViT LoRA rank (must match training config)")
    parser.add_argument("--vit_lora_alpha", type=int, default=64,
                        help="ViT LoRA alpha (must match training config)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base model from {args.base_model} ...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )

    print(f"Loading LLM LoRA adapter from {args.adapter_path} ...")
    model = PeftModel.from_pretrained(model, args.adapter_path)

    print("Merging LoRA weights into base model ...")
    model = model.merge_and_unload()

    # Load non-PEFT trainable params (ViT LoRA, vggt_ca, merger, distill, etc.)
    non_peft_path = Path(args.adapter_path) / "non_peft_trainable.safetensors"
    if non_peft_path.exists():
        from safetensors.torch import load_file
        extra = load_file(str(non_peft_path))

        # Separate ViT LoRA params from other params
        vit_lora = {}  # {base_key: {'lora_A': tensor, 'lora_B': tensor}}
        peft_injected_lora = {}  # {base_key: {'lora_A': tensor, 'lora_B': tensor}} for non-ViT (e.g. camera_film_xattn)
        peft_base_layer = {}  # {remapped_key: tensor} for trained base_layer weights
        other_params = {}
        # After merge_and_unload(), PEFT-wrapped layers are restored to plain Linear.
        # BUT: PeftModel.from_pretrained reloads base from the original model, NOT from the
        # trained checkpoint. So merge_and_unload computes: original_base + LoRA_delta,
        # losing any updates to base_layer itself during training.
        #
        # We need to manually reconstruct: trained_base + LoRA_delta
        for k, v in extra.items():
            if '.lora_A' in k or '.lora_B' in k:
                if '.blocks.' in k:
                    # ViT LoRA: need manual merge (not handled by PEFT merge_and_unload)
                    base_key = k.rsplit('.', 1)[0]
                    ab = k.rsplit('.', 1)[1]
                    vit_lora.setdefault(base_key, {})[ab] = v
                else:
                    # Non-ViT PEFT LoRA (camera_film_xattn.q_proj etc.)
                    # Extract: "xxx.q_proj.lora_A.default.weight" → base="xxx.q_proj", ab="lora_A"
                    # Remove ".default.weight" suffix first
                    clean = k.replace('.default.weight', '')
                    parts = clean.rsplit('.', 1)  # ['xxx.q_proj', 'lora_A']
                    base_key = parts[0]
                    ab = parts[1]
                    peft_injected_lora.setdefault(base_key, {})[ab] = v
            elif '.base_layer.' in k:
                # Trained base weight: remap "xxx.q_proj.base_layer.weight" → "xxx.q_proj.weight"
                remapped = k.replace('.base_layer.', '.')
                peft_base_layer[remapped] = v
            else:
                other_params[k] = v

        # Merge ViT LoRA into original weights: weight += (lora_B @ lora_A) * scaling
        state_dict = model.state_dict()
        vit_lora_r = args.vit_lora_r
        vit_lora_alpha = args.vit_lora_alpha
        scaling = vit_lora_alpha / vit_lora_r
        for base_key, lora in vit_lora.items():
            weight_key = base_key + '.weight'
            if weight_key in state_dict and 'lora_A' in lora and 'lora_B' in lora:
                delta = (lora['lora_B'].to(torch.bfloat16) @ lora['lora_A'].to(torch.bfloat16)) * scaling
                state_dict[weight_key] = state_dict[weight_key] + delta
                print(f"  merged ViT LoRA: {base_key} (r={vit_lora_r}, alpha={vit_lora_alpha})")
            else:
                print(f"  WARNING: could not merge {base_key}, weight_key={weight_key} not found")

        # Fix PEFT-injected layers (camera_film_xattn etc.):
        # merge_and_unload used ORIGINAL base, but we have the TRAINED base.
        # Overwrite with: trained_base + LoRA_delta (using LLM LoRA scaling = 128/64 = 2)
        lora_scaling = 128 / 64  # lora_alpha / lora_r from Stage 1 config
        for remapped_key, trained_base in peft_base_layer.items():
            if remapped_key in state_dict:
                # Check if we have LoRA for this layer
                # remapped_key = "model.visual.camera_film_xattn.q_proj.weight"
                # base_key for lora lookup = "model.visual.camera_film_xattn.q_proj"
                lora_base = remapped_key.rsplit('.', 1)[0]  # remove .weight/.bias
                if remapped_key.endswith('.weight') and lora_base in peft_injected_lora:
                    lora = peft_injected_lora[lora_base]
                    if 'lora_A' in lora and 'lora_B' in lora:
                        delta = (lora['lora_B'].to(torch.bfloat16) @ lora['lora_A'].to(torch.bfloat16)) * lora_scaling
                        state_dict[remapped_key] = trained_base.to(torch.bfloat16) + delta
                        print(f"  reconstructed PEFT layer: {remapped_key} = trained_base + LoRA_delta")
                    else:
                        state_dict[remapped_key] = trained_base.to(torch.bfloat16)
                        print(f"  restored trained base (no LoRA): {remapped_key}")
                else:
                    # bias or no LoRA: just use trained base
                    state_dict[remapped_key] = trained_base.to(torch.bfloat16)
                    print(f"  restored trained base: {remapped_key}")
            else:
                print(f"  WARNING: {remapped_key} not found in merged model state_dict")

        model.load_state_dict(state_dict)

        # Load other non-LoRA params (vggt_ca, merger, distill, etc.)
        if other_params:
            missing, unexpected = model.load_state_dict(other_params, strict=False)
            print(f"Loaded {len(other_params)} non-LoRA params")
            if unexpected:
                print(f"  unexpected keys: {unexpected}")

        print(f"Processed {len(extra)} non-PEFT params from {non_peft_path}")
        print(f"  ViT LoRA merged: {len(vit_lora)} layers")
        print(f"  Other params loaded: {len(other_params)}")
    else:
        print(f"  no non_peft_trainable.safetensors found at {args.adapter_path}, skipping")

    print(f"Saving merged model to {args.output_dir} ...")
    model.save_pretrained(args.output_dir, safe_serialization=True)

    # Copy tokenizer & processor from adapter checkpoint (has latest config)
    for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "processor_config.json"]:
        src = Path(args.adapter_path) / name
        if not src.exists():
            src = Path(args.base_model) / name
        if src.exists():
            shutil.copy2(src, output_dir / name)
            print(f"  copied {name}")

    # Also save processor from base if available
    try:
        processor = AutoProcessor.from_pretrained(args.base_model)
        processor.save_pretrained(args.output_dir)
        print("  saved processor")
    except Exception as e:
        print(f"  warning: could not save processor: {e}")

    print("Done!")


if __name__ == "__main__":
    main()
