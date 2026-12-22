import transformers
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="Qwen/Qwen2.5-VL-3B-Instruct")
    tune_mm_llm: bool = field(default=False)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)
    tune_vggt_ca: bool = field(default=True)
    vggt_model_path: Optional[str] = field(default="")
    vggt_micro_batch_size: int = field(
        default=1,
        metadata={
            "help": (
                "Maximum number of independent equal-view scenes encoded per "
                "frozen VGGT call. Different frame counts are grouped "
                "separately; 1 preserves the legacy serial path."
            )
        },
    )
    vggt_require_single_frame_scenes: bool = field(
        default=False,
        metadata={
            "help": (
                "Fail immediately if a training batch contains a multi-frame "
                "scene. Use this as a fail-closed Bridge single-camera data "
                "contract; leave false for multi-view datasets."
            )
        },
    )
    enable_strict_fastpath: bool = field(
        default=False,
        metadata={
            "help": (
                "Use CPU scene/grid metadata and the shape-derived VGGT RoPE "
                "bound to remove CUDA scalar synchronizations without changing "
                "batching, scene boundaries, or model math. False preserves the "
                "legacy synchronization path."
            )
        },
    )
    reuse_vlm_action_kv: bool = field(
        default=False,
        metadata={
            "help": (
                "Reuse the native Qwen decoder attention K/V in the action "
                "stream instead of recomputing RMSNorm, K/V projections and "
                "K RoPE. The optimized custom Qwen runtime is required."
            )
        },
    )
    compact_action_batch: bool = field(
        default=False,
        metadata={
            "help": (
                "Run the LingBot action stream only for samples with active "
                "action targets. The full VLM and VGGT batch and LM loss are "
                "unchanged; DINO and the action stream receive only complete "
                "active scenes. Ranks without an active action retain one "
                "masked dummy scene so distributed backward hooks stay uniform."
            )
        },
    )
    numeric_debug_checks: bool = field(
        default=False,
        metadata={
            "help": (
                "Run expensive per-layer NaN/Inf scans in the custom Qwen-VL "
                "runtime. Vision RoPE reconstruction and initialization/first-"
                "step health checks remain enabled regardless of this flag."
            )
        },
    )
    # ViT LoRA (Stage 2: apply LoRA to last N layers of QwenViT)
    tune_vit_lora: bool = field(default=False)
    vit_lora_layers: int = field(default=6)
    vit_lora_r: int = field(default=16)
    vit_lora_alpha: int = field(default=32)
    vit_lora_target_scope: str = field(
        default="attention",
        metadata={
            "help": (
                "QwenViT LoRA targets: 'attention' wraps qkv/proj for backward "
                "compatibility; 'all_linear' also wraps MLP fc1/fc2. Native, "
                "deepstack and VGGT connectors are always excluded."
            )
        },
    )
    # Distillation
    distill_lambda: float = field(default=0.0, metadata={"help": "Weight for VGGT→ViT distillation loss. 0 = disabled."})
    # Auto Stage 2: after Stage 1, automatically switch to Stage 2
    auto_stage2: bool = field(default=False)
    stage2_lr: float = field(default=2e-5)
    stage2_epochs: int = field(default=1)
    stage2_dataset: str = field(default="")
    # Stage 3: Flow Matching Action Expert
    tune_action_expert: bool = field(default=False, metadata={"help": "Enable Stage 3 action expert training."})
    action_expert_ckpt: Optional[str] = field(default=None, metadata={"help": "Path to a FlowMatchingWithExpert checkpoint (with vlm.* prefix). Loads action expert + VLM weights from here instead of model_name_or_path."})
    reinit_action_expert: bool = field(
        default=False,
        metadata={
            "help": (
                "Load only vlm.* weights from the Stage 3 checkpoint and initialize "
                "all non-VLM action modules from scratch."
            )
        },
    )
    action_expert_config: Optional[str] = field(default=None, metadata={"help": "Path to action expert YAML config. Overrides individual action expert args."})
    action_head_type: str = field(default="lingbot", metadata={"help": "Action head type: 'lingbot' | 'gr00t' | 'vla_adapter'."})
    action_expert_hidden_size: int = field(default=768, metadata={"help": "Hidden size for action expert (can differ from VLM)."})
    action_dim: int = field(default=7, metadata={"help": "Actual DOF of the robot."})
    max_action_dim: int = field(default=32, metadata={"help": "Padded max action dimension."})
    state_dim: int = field(default=7, metadata={"help": "Actual state dimension."})
    max_state_dim: int = field(default=32, metadata={"help": "Padded max state dimension."})
    use_action_state_padding: bool = field(
        default=False,
        metadata={
            "help": (
                "Pad action/state feature dimensions to max_action_dim and "
                "max_state_dim. Disabled by default, so the action expert uses "
                "the robot-native action_dim/state_dim widths. This does not "
                "control temporal padding to n_action_steps."
            )
        },
    )
    n_action_steps: int = field(default=25, metadata={"help": "Number of action prediction steps."})
    action_expert_intermediate_size: int = field(default=2752, metadata={"help": "Intermediate size for action expert MLP."})
    flow_loss_weight: float = field(default=1.0, metadata={"help": "Weight for flow matching loss."})
    flow_loss_type: str = field(
        default="auto",
        metadata={
            "help": "Pointwise flow objective: 'auto', 'l1', or 'mse'."
        },
    )
    lm_loss_weight: float = field(default=1.0, metadata={"help": "Weight for LM loss. Set to 0 to disable LM loss."})
    use_ki: bool = field(default=True, metadata={"help": "Knowledge Isolation: detach VLM K/V for action expert."})
    # DINOv2 + VGGT spatial feature fusion for action expert
    enable_dino: bool = field(default=False, metadata={"help": "Enable DINOv2+VGGT spatial fusion for action expert."})
    dino_model_path: str = field(default="facebook/dinov2-large", metadata={"help": "Path or HF name for DINOv2 model."})
    tune_dino: bool = field(default=True, metadata={"help": "If True, DINOv2 backbone is trainable. If False, only merger/proj are trained."})
    reset_dino_backbone_from_pretrained: bool = field(
        default=False,
        metadata={
            "help": (
                "After loading the Stage-3 checkpoint, replace only "
                "dino_encoder.dino with dino_model_path. Keep the checkpoint's "
                "action expert, LoRA, DINO projection and scene resampler."
            )
        },
    )
    # Scene Resampler (Perceiver-style fixed-length visual tokens)
    num_scene_tokens: int = field(default=64, metadata={"help": "Number of fixed scene tokens from Perceiver Resampler."})
    scene_resampler_depth: int = field(default=4, metadata={"help": "Number of Perceiver Resampler blocks."})
    scene_resampler_heads: int = field(default=8, metadata={"help": "Number of attention heads in Perceiver Resampler."})
    dino_scene_micro_batch_size: int = field(
        default=1,
        metadata={
            "help": (
                "Number of independent robot scenes whose images are processed "
                "together by DINOv2. 1 preserves the legacy per-sample path."
            )
        },
    )

@dataclass
class DataArguments:
    dataset_use: str = field(default="")
    dataset_sampling_seed: int = field(
        default=0,
        metadata={
            "help": (
                "Seed used for deterministic per-dataset percentage sampling. "
                "Every distributed rank must use the same value."
            )
        },
    )
    strict_sample_contract: bool = field(
        default=False,
        metadata={
            "help": (
                "Fail closed on image/placeholder mismatches, over-length "
                "sequences, or missing LM labels. Enable for formal cotrain."
            )
        },
    )
    sample_replacement_attempts: int = field(
        default=0,
        metadata={
            "help": (
                "Deterministically replace malformed JSON/VQA rows within the "
                "same source/capability. 0 preserves fail-closed behavior."
            )
        },
    )
    sample_replacement_abort_rate: float = field(
        default=0.0,
        metadata={
            "help": (
                "Abort when per-worker invalid candidate rows exceed this "
                "fraction after sample_replacement_abort_after requests. "
                "0 disables the aggregate threshold."
            )
        },
    )
    sample_replacement_abort_after: int = field(
        default=0,
        metadata={
            "help": "Minimum per-worker requests before enforcing the invalid-row rate."
        },
    )
    data_flatten: bool = field(default=False)
    data_packing: bool = field(default=False)
    base_interval: int = field(default=2)
    max_pixels: int = field(default=28 * 28 * 576)
    min_pixels: int = field(default=28 * 28 * 16)
    video_max_frames: Optional[int] = field(default=8)
    video_min_frames: Optional[int] = field(default=4)
    video_max_pixels: int = field(default=1024 * 28 * 28)
    video_min_pixels: int = field(default=256 * 28 * 28)
    video_fps: float = 2
    max_images: int = field(default=0, metadata={"help": "Max images per sample. 0 = no limit. Samples exceeding this are dropped."})
    # LeRobot dataset
    lerobot_data_config: Optional[str] = field(
        default=None,
        metadata={"help": "Path to LeRobot dataset YAML config. When set, creates a LeRobot dataset and concatenates with JSON datasets."}
    )
    lerobot_eval_data_config: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to a LeRobot YAML config for a held-out eval set. "
            "Training loss is read just before each row is updated on, so it is "
            "optimistic and carries a per-epoch sawtooth; an episode-disjoint "
            "held-out set is the only signal that shows real progress. The "
            "config must point at an annotation file whose episodes do not "
            "appear in training -- stride-1 rows make random row splits leak."
        },
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."
        },
    )
    mm_projector_lr: Optional[float] = None
    vision_tower_lr: Optional[float] = None
    # Stage 3b: separate VLM optimizer params to prevent degradation
    vlm_lr_scale: float = field(default=0.1, metadata={"help": "VLM lr = learning_rate * vlm_lr_scale (default 0.1)."})
    llm_lr_scale: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "Language-model lr scale relative to learning_rate. When "
                "unset, inherits vlm_lr_scale for backward compatibility."
            )
        },
    )
    vision_lr_scale: Optional[float] = field(
        default=None,
        metadata={
            "help": (
                "QwenViT and visual-connector lr scale relative to "
                "learning_rate. When unset, inherits vlm_lr_scale."
            )
        },
    )
    vlm_weight_decay: float = field(default=0.0, metadata={"help": "Weight decay for VLM params (default 0 to avoid decay without gradient)."})

    ## Lora config
    lora_enable: bool = field(default=False)
    lora_r: int = field(default=64)
    lora_alpha: int = field(default=128)
    lora_dropout: float = field(default=0.0)
    merge_loaded_lora_for_full_llm: bool = field(
        default=False,
        metadata={
            "help": (
                "For Stage-3 continuation, construct and load the checkpoint's "
                "LoRA adapters, merge them into the base Qwen weights, remove "
                "the adapters, and then train the full language model."
            )
        },
    )
    merge_loaded_vit_lora_for_full_vision: bool = field(
        default=False,
        metadata={
            "help": (
                "For Stage-3 continuation, reconstruct any QwenViT LoRA in "
                "the parent checkpoint, merge it into the native vision "
                "weights, remove the adapters, and train the full native "
                "QwenViT. External VGGT weights remain frozen."
            )
        },
    )
    freeze_vlm: bool = field(default=False, metadata={"help": "Freeze entire VLM including LoRA. Only action expert trains."})
    # Debug: parameter sanity check
    param_sanity_check: bool = field(default=False, metadata={"help": "Snapshot key params at step 0/end and report changes."})
    skip_final_save: bool = field(
        default=False,
        metadata={"help": "Skip the final model/processor save. Intended for bounded smoke tests only."},
    )
    sampler_cost_window_steps: int = field(
        default=1,
        metadata={
            "help": (
                "Number of neighboring global steps used for exact visual-cost "
                "bucketing. 1 disables cross-step height grouping; values above "
                "1 require fingerprinted VGGT height metadata."
            )
        },
    )
    sampler_align_declared_exposures: bool = field(
        default=False,
        metadata={
            "help": (
                "Explicitly round a declared mixture epoch up to a complete "
                "global batch while preserving its declared sampling ratios."
            )
        },
    )
