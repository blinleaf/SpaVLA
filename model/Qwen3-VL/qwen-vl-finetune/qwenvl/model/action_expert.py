"""
Flow Matching Action Expert with Shared Attention (Lingbot-VLA style).

Architecture: Each VLM decoder layer is paired with an ActionExpertLayer.
- VLM: causal self-attention (only sees VLM tokens)
- Action: full attention over VLM_KV + Action_KV (sees everything)
- Gradient isolation via use_ki: VLM Q,K,V detached when True

Key: action expert hidden_size can differ from VLM hidden_size.
Only the attention head config (num_heads, num_kv_heads, head_dim) must match,
since Q/K/V projections map from hidden_size → num_heads * head_dim.

Reference: side_projects/lingbot-vla/.../modeling_lingbot_vla.py
"""

import math
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers.activations import ACT2FN
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm


# ──────────────────────────────────────────────────────────────────────
# Sinusoidal Time Embedding
# ──────────────────────────────────────────────────────────────────────

def create_sinusoidal_pos_embedding(
    time: Tensor, dimension: int,
    min_period: float = 4e-3, max_period: float = 4.0,
) -> Tensor:
    """Sine-cosine positional embedding for scalar timesteps.
    Args:
        time: (B,) float tensor in [0, 1]
        dimension: embedding dimension (must be even)
        min_period: minimum period (4e-3 for [0,1] timesteps, matching Lingbot-VLA)
        max_period: maximum period (4.0 for [0,1] timesteps, matching Lingbot-VLA)
    Returns: (B, dimension)
    """
    assert dimension % 2 == 0
    device = time.device
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float32, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None].float()
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1).to(time.dtype)


def sample_beta(alpha: float, beta: float, bsize: int, device) -> Tensor:
    """Sample from Beta(alpha, beta) via inverse CDF of Gamma ratio."""
    gamma1 = torch.rand((bsize,), device=device).pow(1.0 / alpha)
    gamma2 = torch.rand((bsize,), device=device).pow(1.0 / beta)
    return gamma1 / (gamma1 + gamma2)


def apply_knowledge_isolation(
    vlm_k: Tensor,
    vlm_v: Tensor,
    use_ki: bool,
) -> Tuple[Tensor, Tensor]:
    """Detach VLM K/V from the action-loss graph when KI is enabled."""
    if use_ki:
        return vlm_k.detach(), vlm_v.detach()
    return vlm_k, vlm_v


def _is_unmerged_vanilla_lora_projection(projection: nn.Module) -> bool:
    """Return whether ``projection`` can use stochastic-safe base reuse."""

    required = (
        "base_layer",
        "lora_A",
        "lora_B",
        "lora_dropout",
        "scaling",
        "active_adapters",
        "lora_variant",
        "_cast_input_dtype",
    )
    if not all(hasattr(projection, name) for name in required):
        return False
    if bool(getattr(projection, "disable_adapters", False)) or bool(
        getattr(projection, "merged", False)
    ):
        return False
    active = [
        adapter
        for adapter in projection.active_adapters
        if adapter in projection.lora_A
    ]
    if any(adapter in projection.lora_variant for adapter in active):
        raise ValueError("VLM K/V base reuse supports vanilla LoRA only")
    return bool(active)


def _add_lora_to_projection_base(
    projection: nn.Module,
    hidden_states: Tensor,
    base_projection: Tensor,
) -> Tensor:
    """Mirror PEFT Linear.forward after base_layer without another base GEMM."""

    if not _is_unmerged_vanilla_lora_projection(projection):
        raise TypeError(
            "LoRA base reuse requires an active unmerged vanilla LoRA projection"
        )
    result = base_projection
    result_dtype = result.dtype
    adapted_input = hidden_states
    for adapter in projection.active_adapters:
        if adapter not in projection.lora_A:
            continue
        lora_a = projection.lora_A[adapter]
        adapted_input = projection._cast_input_dtype(
            adapted_input,
            lora_a.weight.dtype,
        )
        result = result + (
            projection.lora_B[adapter](
                lora_a(projection.lora_dropout[adapter](adapted_input))
            )
            * projection.scaling[adapter]
        )
    return result.to(result_dtype)


def build_action_key_padding_mask(
    vlm_key_padding_mask: Tensor | None,
    action_seq_len: int,
) -> Tensor | None:
    """Extend the VLM valid-token mask over always-valid action tokens.

    PyTorch scaled-dot-product attention interprets ``True`` as an allowed
    element.  The returned (B,1,1,L_vlm+L_action) mask broadcasts across heads
    and action queries without ever coupling different batch samples.
    """
    if vlm_key_padding_mask is None:
        return None
    if vlm_key_padding_mask.ndim != 2:
        raise ValueError(
            "LingBot action attention requires a padded 2-D VLM attention "
            f"mask, got shape {tuple(vlm_key_padding_mask.shape)}"
        )
    if int(action_seq_len) <= 0:
        raise ValueError("action_seq_len must be positive")
    valid_vlm = vlm_key_padding_mask.to(dtype=torch.bool)
    valid_action = torch.ones(
        valid_vlm.shape[0],
        int(action_seq_len),
        dtype=torch.bool,
        device=valid_vlm.device,
    )
    return torch.cat([valid_vlm, valid_action], dim=-1)[:, None, None, :]


def repeat_batch_for_flow_draws(
    tensor: Tensor,
    repeats: int,
    *,
    batch_dim: int = 0,
) -> Tensor:
    """Repeat each sample contiguously without mixing independent scenes.

    The ordering is sample-major: ``[s0r0, s0r1, ..., s1r0, ...]``.  Returning
    the original tensor for ``repeats == 1`` keeps the historical LingBot path
    byte-for-byte unchanged, including its RNG and view behavior.
    """
    repeats = int(repeats)
    if repeats < 1:
        raise ValueError(f"flow repeats must be >= 1, got {repeats}")
    if repeats == 1:
        return tensor
    if tensor.ndim == 0:
        raise ValueError("cannot repeat a scalar along a batch dimension")
    batch_dim = int(batch_dim)
    if batch_dim < 0:
        batch_dim += tensor.ndim
    if batch_dim < 0 or batch_dim >= tensor.ndim:
        raise ValueError(
            f"batch_dim {batch_dim} is invalid for shape {tuple(tensor.shape)}"
        )
    batch_first = tensor.movedim(batch_dim, 0)
    expanded = batch_first.unsqueeze(1).expand(
        -1,
        repeats,
        *([-1] * (batch_first.ndim - 1)),
    )
    repeated = expanded.reshape(
        batch_first.shape[0] * repeats,
        *batch_first.shape[1:],
    )
    return repeated.movedim(0, batch_dim)


# ──────────────────────────────────────────────────────────────────────
# AdaRMSNorm — RMSNorm + FiLM (timestep-conditioned)
# ──────────────────────────────────────────────────────────────────────

class AdaRMSNorm(nn.Module):
    """RMSNorm with FiLM modulation from timestep conditioning.
    Produces (normalized_x, gate) where gate is used for gated residuals.
    Zero-initialized so that at init: output ≈ RMSNorm(x), gate = 0.
    """

    def __init__(self, hidden_size: int, cond_dim: int, eps: float = 1e-6):
        super().__init__()
        self.variance_epsilon = eps
        self.hidden_size = hidden_size
        # Single linear: cond → (gamma, beta, gate), all zero-init
        self.gamma_beta_gate = nn.Linear(cond_dim, hidden_size * 3, bias=True)
        self._zero_init()

    def _zero_init(self):
        nn.init.zeros_(self.gamma_beta_gate.weight)
        nn.init.zeros_(self.gamma_beta_gate.bias)

    def forward(self, hidden_states: Tensor, cond: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Args:
            hidden_states: (B, L, H)
            cond: (B, cond_dim)
        Returns:
            (normalized_states, gate) both (B, L, H)
        """
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)

        modulation = self.gamma_beta_gate(cond)  # (B, H*3)
        if x.ndim == 3:
            modulation = modulation.unsqueeze(1)  # (B, 1, H*3)
        gamma, beta, gate = torch.chunk(modulation, 3, dim=-1)
        x = (1.0 + gamma.float()) * x + beta.float()
        return x.to(input_dtype), gate


# ──────────────────────────────────────────────────────────────────────
# Action Expert Config
# ──────────────────────────────────────────────────────────────────────

@dataclass
class ActionExpertConfig:
    # ── Action head type: "lingbot" | "gr00t" | "vla_adapter" ──
    action_head_type: str = "lingbot"
    # Action expert's own hidden dimension (can differ from VLM)
    hidden_size: int = 768
    # Attention head config — MUST match VLM for shared attention (lingbot only)
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    # Architecture
    num_layers: int = 36
    intermediate_size: int = 2752
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    attention_bias: bool = False
    # Action/state dimensions
    max_action_dim: int = 32
    max_state_dim: int = 32
    n_action_steps: int = 16
    num_inference_steps: int = 10
    # Time embedding
    time_embed_dim: int = 256
    # Beta distribution for time sampling
    time_alpha: float = 1.5
    time_beta: float = 1.0
    flow_sig_min: float = 0.001
    flow_loss_weight: float = 1.0
    # Independent (noise, timestep) draws per distinct VLM/scene encoding.
    repeated_diffusion_steps: int = 1
    # Pointwise flow objective. "auto" preserves the current LingBot L1 default
    # and the fixed GR00T/VLA-Adapter MSE objective. Historical LingBot
    # checkpoints trained with MSE must opt in explicitly.
    flow_loss_type: str = "auto"
    lm_loss_weight: float = 1.0  # 0 = disable LM loss (only action loss updates VLM)
    # Knowledge Isolation: when True, the VLM K/V handed to the action expert are
    # detached, so flow_loss does NOT backprop into the VLM (LoRA is then shaped by
    # lm_loss alone). Set False to let the action objective actually train the VLM.
    use_ki: bool = True
    # DINOv2 + VGGT spatial feature fusion
    enable_dino: bool = False
    dino_model_name: str = "facebook/dinov2-large"
    vggt_dim: int = 2048
    dino_merge_size: int = 4
    # Scene Resampler (Perceiver-style, replaces ActionPatchMerger)
    num_scene_tokens: int = 64
    scene_resampler_depth: int = 4
    scene_resampler_heads: int = 8
    vggt_layer_indices: tuple = (11, 17, 23)
    # Independent robot scenes whose images are processed per DINOv2 call.
    # The resampler remains per-scene to preserve the exact legacy BF16 path.
    dino_scene_micro_batch_size: int = 1
    # ── GR00T-specific ──
    dit_num_layers: int = 12
    dit_num_heads: int = 8
    dit_head_dim: int = 64
    dit_cross_attn_dim: int = 0  # 0 = auto (set to VLM hidden_size)
    num_future_tokens: int = 4
    interleave_self_attention: bool = False  # True = alternate cross-attn / self-attn layers
    # ── VLA-Adapter-specific ──
    num_action_queries: int = 64
    adapter_num_blocks: int = 24
    adapter_hidden_dim: int = 4096
    use_proprio: bool = True


def compute_lm_loss_if_enabled(
    *,
    lm_head: nn.Module,
    hidden_states: Tensor,
    labels: Tensor | None,
    lm_loss_weight: float,
    vlm_trainable: bool,
    return_details: bool = False,
) -> Tensor | None | tuple[Tensor | None, Tensor | None, Tensor | None]:
    """Compute assistant-token loss only when the global config enables it.

    The weight is a run-level setting, so every distributed rank takes the same
    branch.  In action-only runs this returns a detached scalar zero without
    invoking ``lm_head`` at all; this avoids allocating full-vocabulary logits.
    """
    lm_loss_weight = float(lm_loss_weight)
    if lm_loss_weight < 0:
        raise ValueError(
            f"lm_loss_weight must be non-negative, got {lm_loss_weight}"
        )
    if lm_loss_weight == 0:
        zero = hidden_states.new_zeros(())
        if return_details:
            batch = hidden_states.shape[0]
            return zero, hidden_states.new_zeros(batch), hidden_states.new_zeros(batch)
        return zero
    if labels is None or not vlm_trainable:
        if return_details:
            return None, None, None
        return None

    # Project only supervised next-token positions.  Mixed action/reasoning
    # batches usually label a small fraction of the padded sequence; allocating
    # B x L x vocabulary logits wastes tens of GB.  A permanently ignored
    # dummy row makes every rank execute lm_head exactly once even when that
    # rank happens to receive an all-action batch, preserving ZeRO/DDP hooks.
    shift_hidden = hidden_states[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    valid_mask = shift_labels != -100
    flat_hidden = shift_hidden.view(-1, shift_hidden.size(-1))
    if flat_hidden.shape[0] == 0:
        raise ValueError("LM supervision requires a sequence with at least 2 tokens")
    selected_hidden = flat_hidden[valid_mask.view(-1)]
    dummy_hidden = flat_hidden[:1]
    projected_hidden = torch.cat([dummy_hidden, selected_hidden], dim=0)
    projected_labels = torch.cat(
        [
            shift_labels.new_full((1,), -100),
            shift_labels[valid_mask],
        ],
        dim=0,
    )
    logits = lm_head(projected_hidden).float()
    token_losses = F.cross_entropy(
        logits,
        projected_labels,
        ignore_index=-100,
        reduction="none",
    )
    lm_loss_sum = token_losses.sum()
    valid_tokens = valid_mask.sum().to(lm_loss_sum.dtype)
    lm_loss = distributed_global_target_mean(lm_loss_sum, valid_tokens)
    if not return_details:
        return lm_loss

    per_sample_sum = hidden_states.new_zeros(
        hidden_states.shape[0], dtype=lm_loss_sum.dtype
    )
    # ``scatter_add_`` is well-defined for an empty index.  Avoiding the
    # Python boolean test here removes a scalar CUDA synchronization without
    # changing either the populated or all-ignored-label result.
    sample_ids = valid_mask.nonzero(as_tuple=False)[:, 0]
    per_sample_sum.scatter_add_(
        0, sample_ids, token_losses[1:].detach()
    )
    per_sample_count = valid_mask.sum(dim=-1).to(lm_loss_sum.dtype)
    return lm_loss, per_sample_sum.detach(), per_sample_count.detach()


def flow_matching_pointwise_loss(
    prediction: Tensor,
    target: Tensor,
    loss_type: str,
) -> Tensor:
    """Return the unreduced flow error for an explicit objective.

    Making the objective part of the run config prevents an old MSE checkpoint
    from being silently continued with the newer L1 default.
    """
    normalized = str(loss_type).strip().lower()
    if normalized == "l1":
        return F.l1_loss(prediction, target, reduction="none")
    if normalized == "mse":
        return F.mse_loss(prediction, target, reduction="none")
    raise ValueError(
        f"flow_loss_type must be 'l1' or 'mse', got {loss_type!r}"
    )


def distributed_global_target_mean(
    local_sum: Tensor,
    local_count: Tensor,
) -> Tensor:
    """Return a DDP-gradient-correct mean over globally valid targets.

    DDP averages parameter gradients across ranks. Multiplying each rank's
    local sum by ``world_size / global_count`` therefore yields the gradient of
    ``global_sum / global_count`` after DDP's averaging step. The average of the
    detached per-rank scalar values is the same global mean, so trainer logs
    remain interpretable even when some ranks have zero valid targets.
    """
    if local_sum.ndim != 0 or local_count.numel() != 1:
        raise ValueError("distributed_global_target_mean expects scalar tensors")
    count = local_count.detach().to(device=local_sum.device, dtype=local_sum.dtype)
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        count = count.clone()
        torch.distributed.all_reduce(count, op=torch.distributed.ReduceOp.SUM)
        world_size = torch.distributed.get_world_size()
    return local_sum * (float(world_size) / count.clamp(min=1))


def apply_action_loss_mask(
    dof_mask: Tensor | None,
    action_loss_mask: Tensor | None,
    *,
    validate: bool = True,
) -> Tensor | None:
    """Combine per-DOF padding with an explicit per-sample action route.

    ``reasoning_only`` samples use action_loss_mask=0 because their inputs may
    include a future observation.  The tensor operation keeps one identical
    distributed forward graph while making those samples contribute exactly
    zero action gradient.
    """
    if action_loss_mask is None:
        return dof_mask
    if dof_mask is None:
        raise ValueError("action_loss_mask was provided without dof_mask")
    if action_loss_mask.ndim == 2 and action_loss_mask.shape[1] == 1:
        action_loss_mask = action_loss_mask[:, 0]
    if action_loss_mask.ndim != 1 or action_loss_mask.shape[0] != dof_mask.shape[0]:
        raise ValueError(
            "action_loss_mask must have shape (B,) matching dof_mask; got "
            f"{tuple(action_loss_mask.shape)} vs {tuple(dof_mask.shape)}"
        )
    if validate:
        if not torch.isfinite(action_loss_mask).all():
            raise ValueError("action_loss_mask contains non-finite values")
        if not ((action_loss_mask == 0) | (action_loss_mask == 1)).all():
            raise ValueError("action_loss_mask values must be exactly 0 or 1")
    return dof_mask * action_loss_mask.to(
        device=dof_mask.device,
        dtype=dof_mask.dtype,
    ).unsqueeze(-1)


def reduce_flow_matching_loss(
    pointwise_loss: Tensor,
    dof_mask: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Reduce BxTxD flow errors without diluting action loss by LM-only rows."""
    if pointwise_loss.ndim != 3:
        raise ValueError(
            f"pointwise flow loss must have shape (B,T,D), got "
            f"{tuple(pointwise_loss.shape)}"
        )
    _, horizon, action_dim = pointwise_loss.shape
    if dof_mask is None:
        per_sample = pointwise_loss.mean(dim=(1, 2))
        return (
            per_sample.mean(),
            per_sample,
            pointwise_loss.mean(dim=(0, 1)),
            pointwise_loss.mean(dim=(0, 2)),
        )
    if dof_mask.shape != (pointwise_loss.shape[0], action_dim):
        raise ValueError(
            f"dof_mask must have shape {(pointwise_loss.shape[0], action_dim)}, "
            f"got {tuple(dof_mask.shape)}"
        )

    masked = pointwise_loss * dof_mask[:, None, :]
    valid_dofs = dof_mask.sum(dim=-1)
    per_sample = masked.sum(dim=(1, 2)) / (
        valid_dofs.clamp(min=1) * horizon
    )
    active_samples = (valid_dofs > 0).to(per_sample.dtype)
    loss = distributed_global_target_mean(
        (per_sample * active_samples).sum(),
        active_samples.sum(),
    )
    per_dim_count = dof_mask.sum(dim=0).clamp(min=1) * horizon
    per_dim_loss = masked.sum(dim=(0, 1)) / per_dim_count
    per_horizon_total = dof_mask.sum().clamp(min=1)
    per_horizon_loss = masked.sum(dim=(0, 2)) / per_horizon_total
    return loss, per_sample, per_dim_loss, per_horizon_loss


def reduce_repeated_flow_matching_loss(
    pointwise_loss: Tensor,
    dof_mask: Tensor | None,
    *,
    base_batch_size: int,
    repeats: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Average independent flow draws while preserving per-sample logging.

    The scalar, per-dimension, and per-horizon reductions treat each independent
    draw as an equally weighted target.  Per-sample values are folded back from
    ``B * repeats`` to ``B`` so dataset and supervision-route logging remains
    aligned with the original samples.
    """
    repeats = int(repeats)
    base_batch_size = int(base_batch_size)
    if repeats < 1:
        raise ValueError(f"flow repeats must be >= 1, got {repeats}")
    expected = base_batch_size * repeats
    if pointwise_loss.shape[0] != expected:
        raise ValueError(
            "repeated pointwise loss batch mismatch: "
            f"expected {expected}, got {pointwise_loss.shape[0]}"
        )
    if repeats == 1:
        return reduce_flow_matching_loss(pointwise_loss, dof_mask)

    repeated_mask = (
        repeat_batch_for_flow_draws(dof_mask, repeats)
        if dof_mask is not None
        else None
    )
    loss, per_draw, per_dim, per_horizon = reduce_flow_matching_loss(
        pointwise_loss,
        repeated_mask,
    )
    per_sample = per_draw.reshape(base_batch_size, repeats).mean(dim=1)
    return loss, per_sample, per_dim, per_horizon


# ──────────────────────────────────────────────────────────────────────
# Action Expert Layer (one per VLM decoder layer)
# ──────────────────────────────────────────────────────────────────────

class Qwen3ActionExpertMLP(nn.Module):
    """SwiGLU MLP copied from Qwen3VLTextMLP, using ACT2FN[config.hidden_act]."""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen3ActionExpertLayer(nn.Module):
    """Qwen3 decoder layer adapted for action expert shared attention.

    Copied from Qwen3VLTextDecoderLayer, modified forward to support:
    - compute_qkv(): norm -> QKV projection, return (Q, K, V, gate)
    - post_attn(): o_proj -> gated residual -> MLP -> gated residual

    Key changes from original:
    - input_layernorm / post_attention_layernorm replaced with AdaRMSNorm
    - Q/K/V/O projections use config.attention_bias (False for Qwen3)
    - q_norm/k_norm use Qwen3VLTextRMSNorm (learnable weight, matching VLM)
    """

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim

        # Attention projections (matching Qwen3VLTextAttention, no bias by default)
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)

        # Per-head RMSNorm (matching VLM's q_norm/k_norm — learnable weight)
        self.q_norm = Qwen3VLTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3VLTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # MLP (same structure as Qwen3VLTextMLP)
        self.mlp = Qwen3ActionExpertMLP(config)

        # AdaRMSNorm (replaces original RMSNorm for timestep conditioning)
        self.input_layernorm = AdaRMSNorm(config.hidden_size, config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = AdaRMSNorm(config.hidden_size, config.hidden_size, eps=config.rms_norm_eps)

    def compute_qkv(self, hidden_states: Tensor, timestep_cond: Tensor):
        """Phase 1: AdaRMSNorm + QKV projection.
        Returns: (q, k, v, gate1)
            q: (B, L, num_heads, head_dim)
            k: (B, L, num_kv_heads, head_dim)
            v: (B, L, num_kv_heads, head_dim)
            gate1: (B, 1, hidden_size) for gated residual
        """
        normed, gate = self.input_layernorm(hidden_states, timestep_cond)
        B, L = normed.shape[:2]
        q = self.q_norm(self.q_proj(normed).view(B, L, self.num_heads, self.head_dim))
        k = self.k_norm(self.k_proj(normed).view(B, L, self.num_kv_heads, self.head_dim))
        v = self.v_proj(normed).view(B, L, self.num_kv_heads, self.head_dim)
        return q, k, v, gate

    def post_attn(self, hidden_states: Tensor, attn_output: Tensor,
                  gate: Tensor, timestep_cond: Tensor) -> Tensor:
        """Phase 2: o_proj -> gated residual -> AdaRMSNorm -> MLP -> gated residual.
        Args:
            hidden_states: (B, L, hidden_size) — input to this layer
            attn_output: (B, L, num_heads*head_dim) — raw concat attention output
            gate: (B, 1, hidden_size) from compute_qkv
            timestep_cond: (B, hidden_size) — timestep conditioning
        Returns: (B, L, hidden_size)
        """
        attn_out = self.o_proj(attn_output)
        hidden_states = hidden_states + attn_out * gate

        normed, gate2 = self.post_attention_layernorm(hidden_states, timestep_cond)
        hidden_states = hidden_states + self.mlp(normed) * gate2
        return hidden_states


def _lingbot_action_layer_forward(
    *,
    action_layer: Qwen3ActionExpertLayer,
    action_hidden: Tensor,
    timestep_cond: Tensor,
    vlm_k: Tensor,
    vlm_v: Tensor,
    action_cos: Tensor,
    action_sin: Tensor,
    action_attention_mask: Tensor | None,
    action_repeat_factor: int,
) -> Tensor:
    """Run one LingBot action layer against per-sample VLM conditions.

    ``vlm_k`` and ``vlm_v`` stay at the distinct scene batch B until this
    function.  Expanding them here keeps checkpoint inputs B-sized while the
    action computation uses the required B*R independent flow draws.
    """
    action_repeat_factor = int(action_repeat_factor)
    if action_repeat_factor < 1:
        raise ValueError(
            "action_repeat_factor must be >= 1, got "
            f"{action_repeat_factor}"
        )
    if vlm_k.shape[0] != vlm_v.shape[0]:
        raise ValueError(
            f"VLM K/V batch mismatch: {vlm_k.shape[0]} != {vlm_v.shape[0]}"
        )
    expected_action_batch = vlm_k.shape[0] * action_repeat_factor
    if action_hidden.shape[0] != expected_action_batch:
        raise ValueError(
            "action batch does not match VLM conditions and repeats: "
            f"{action_hidden.shape[0]} != {vlm_k.shape[0]} * "
            f"{action_repeat_factor}"
        )

    # Action expert Q/K/V and M-RoPE.
    act_q, act_k, act_v, act_gate = action_layer.compute_qkv(
        action_hidden,
        timestep_cond,
    )
    act_q_t = act_q.transpose(1, 2)
    act_k_t = act_k.transpose(1, 2)
    act_q_t, act_k_t = _apply_rotary_pos_emb(
        act_q_t,
        act_k_t,
        action_cos,
        action_sin,
    )
    act_q = act_q_t.transpose(1, 2)
    act_k = act_k_t.transpose(1, 2)

    # Expand each scene's VLM K/V only for its own R action draws.
    action_vlm_k = repeat_batch_for_flow_draws(
        vlm_k,
        action_repeat_factor,
    )
    action_vlm_v = repeat_batch_for_flow_draws(
        vlm_v,
        action_repeat_factor,
    )
    full_k = torch.cat([action_vlm_k, act_k], dim=1)
    full_v = torch.cat([action_vlm_v, act_v], dim=1)

    act_num_kv_groups = action_layer.num_heads // action_layer.num_kv_heads
    act_q_attn = act_q.transpose(1, 2)
    full_k_attn = _repeat_kv(full_k.transpose(1, 2), act_num_kv_groups)
    full_v_attn = _repeat_kv(full_v.transpose(1, 2), act_num_kv_groups)

    batch_size, action_seq_len = action_hidden.shape[:2]
    act_attn_out = F.scaled_dot_product_attention(
        act_q_attn,
        full_k_attn,
        full_v_attn,
        attn_mask=action_attention_mask,
        is_causal=False,
        dropout_p=0.0,
    )
    act_attn_out = (
        act_attn_out.transpose(1, 2)
        .reshape(batch_size, action_seq_len, -1)
        .contiguous()
    )
    return action_layer.post_attn(
        action_hidden,
        act_attn_out,
        act_gate,
        timestep_cond,
    )


# ──────────────────────────────────────────────────────────────────────
# SceneResamplerBlock — Flamingo-style dual cross-attention block
# ──────────────────────────────────────────────────────────────────────

class SceneResamplerBlock(nn.Module):
    """One block of the Scene Resampler (Flamingo 合并式).

    Each block: cross_attn_dino(KV=cat(dino_mem, queries))
              → gated cross_attn_vggt(KV=cat(vggt_mem, queries))
              → MLP
    No independent self_attn — latents communicate through KV containing latents.
    """

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.cross_attn_dino = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross_attn_vggt = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_dino = nn.LayerNorm(dim)
        self.norm_vggt = nn.LayerNorm(dim)
        self.norm_dino_mem = nn.LayerNorm(dim)
        self.norm_vggt_mem = nn.LayerNorm(dim)
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        # VGGT gate: tanh(alpha) * vggt_xattn, init small
        self.alpha = nn.Parameter(torch.tensor(5e-2))

    def forward(self, q: Tensor, dino_mem: Tensor, vggt_mem: Tensor) -> Tensor:
        """
        Args:
            q: (B, N_q, D) — learnable scene queries
            dino_mem: (B, M, D) — projected DINOv2 features
            vggt_mem: (B, M, D) — projected VGGT features (weighted sum of layers)
        Returns:
            q: (B, N_q, D)
        """
        # DINO cross-attention: KV = cat(dino_mem, q)
        q_normed = self.norm_dino(q)
        dino_kv = torch.cat([self.norm_dino_mem(dino_mem), q_normed], dim=1)
        q = q + self.cross_attn_dino(q_normed, dino_kv, dino_kv)[0]

        # VGGT gated cross-attention: KV = cat(vggt_mem, q)
        q_normed = self.norm_vggt(q)
        vggt_kv = torch.cat([self.norm_vggt_mem(vggt_mem), q_normed], dim=1)
        q = q + torch.tanh(self.alpha) * self.cross_attn_vggt(q_normed, vggt_kv, vggt_kv)[0]

        # MLP
        q = q + self.mlp(self.norm_mlp(q))
        return q


# ──────────────────────────────────────────────────────────────────────
# ActionSceneTokenizer — Perceiver Resampler replacing ActionDINOEncoder
# ──────────────────────────────────────────────────────────────────────

class ActionSceneTokenizer(nn.Module):
    """Produce fixed-length scene tokens from DINOv2 + VGGT multi-layer features.

    Replaces ActionDINOEncoder (4×4 merge + element-wise add) with a Perceiver
    Resampler that compresses raw patches into a fixed number of scene tokens,
    independent of input resolution and number of views.
    """

    def __init__(self, dino_model_name: str, hidden_size: int,
                 vggt_dim: int = 2048, num_scene_tokens: int = 64,
                 resampler_depth: int = 4, resampler_heads: int = 8,
                 vggt_layer_indices: tuple = (11, 17, 23)):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        if Path(dino_model_name).name == "dino_config.json":
            from transformers.initialization import no_init_weights

            config = AutoConfig.from_pretrained(dino_model_name, local_files_only=True)
            with no_init_weights():
                self.dino = AutoModel.from_config(config)
        else:
            self.dino = AutoModel.from_pretrained(dino_model_name)
        dino_dim = self.dino.config.hidden_size  # 1024 for ViT-L

        # ImageNet normalization buffers
        self.register_buffer(
            'dino_mean',
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            'dino_std',
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

        # Projections: raw patches → hidden_size
        self.dino_proj = nn.Linear(dino_dim, hidden_size)

        # VGGT multi-layer projections + learnable softmax weights
        self.vggt_layer_indices = vggt_layer_indices
        self.vggt_proj_layers = nn.ModuleDict({
            str(idx): nn.Linear(vggt_dim, hidden_size) for idx in vggt_layer_indices
        })
        self.layer_logits = nn.Parameter(torch.zeros(len(vggt_layer_indices)))

        # Perceiver Resampler
        self.scene_queries = nn.Parameter(torch.randn(num_scene_tokens, hidden_size) * 0.02)
        self.resampler_blocks = nn.ModuleList([
            SceneResamplerBlock(hidden_size, resampler_heads)
            for _ in range(resampler_depth)
        ])
        self.output_norm = nn.LayerNorm(hidden_size)

    def reset_zero_init(self):
        """Reset VGGT path to near-zero initial contribution.
        tanh(alpha=1e-3) ≈ 0.001 gates the output; out_proj uses Xavier init
        (same as default nn.MultiheadAttention) so gradients flow normally."""
        for block in self.resampler_blocks:
            block.alpha.data.fill_(5e-2)
            nn.init.xavier_uniform_(block.cross_attn_vggt.out_proj.weight)
            nn.init.zeros_(block.cross_attn_vggt.out_proj.bias)

    def _encode_frame_memories(
        self,
        vggt_images: Tensor,
        vggt_multi_layer_feat: dict,
    ) -> tuple[Tensor, Tensor]:
        """Encode a flat image batch without assigning images to scenes."""
        target_dtype = self.dino_proj.weight.dtype

        dino_input = (vggt_images - self.dino_mean) / self.dino_std
        dino_out = self.dino(pixel_values=dino_input)
        dino_all = dino_out.last_hidden_state
        num_reg = getattr(self.dino.config, 'num_register_tokens', 0)
        cls = dino_all[:, 0:1]
        patches = dino_all[:, 1 + num_reg:]
        dino_proj = self.dino_proj(
            torch.cat([cls, patches], dim=1).to(target_dtype)
        )

        layer_weights = F.softmax(self.layer_logits, dim=0)
        vggt_proj = None
        for i, idx in enumerate(self.vggt_layer_indices):
            if idx not in vggt_multi_layer_feat:
                raise ValueError(f"VGGT feature layer {idx} is missing")
            feat = vggt_multi_layer_feat[idx].to(target_dtype)
            if feat.shape[0] != vggt_images.shape[0]:
                raise ValueError(
                    f"VGGT layer {idx} has {feat.shape[0]} frames but DINO "
                    f"received {vggt_images.shape[0]}"
                )
            proj = self.vggt_proj_layers[str(idx)](feat)
            weighted = proj * layer_weights[i]
            vggt_proj = weighted if vggt_proj is None else vggt_proj + weighted
        if vggt_proj is None:
            raise ValueError("At least one VGGT feature layer is required")
        return dino_proj, vggt_proj

    def _resample_scene_memories(
        self,
        dino_memory: Tensor,
        vggt_memory: Tensor,
    ) -> Tensor:
        batch_size = dino_memory.shape[0]
        if vggt_memory.shape[0] != batch_size:
            raise ValueError("DINO and VGGT scene batch sizes do not match")
        if batch_size != 1:
            raise ValueError(
                "Scene resampling must run one robot sample at a time; refusing "
                "to batch independent scene memories"
            )
        target_dtype = self.dino_proj.weight.dtype
        q = self.scene_queries.unsqueeze(0).to(target_dtype)
        for block in self.resampler_blocks:
            q = block(q, dino_memory, vggt_memory)
        return self.output_norm(q)

    def forward_scenes(
        self,
        vggt_images: Tensor,
        vggt_multi_layer_feat: dict,
        grid_hw: Tensor,
        frame_counts: list[int],
        dino_scene_micro_batch_size: int,
    ) -> Tensor:
        """Batch DINO images while preserving every robot scene boundary.

        DINO processes a flat image batch because each image is independent.
        The projected frame memories are then split back by ``frame_counts``.
        Multi-view frames belonging to one sample are flattened only within that
        sample. The Perceiver resampler deliberately remains one call per robot
        sample: batching its BF16 attention changes the numerical training path.
        """
        counts = [int(count) for count in frame_counts]
        if not counts or any(count <= 0 for count in counts):
            raise ValueError(f"frame_counts must contain positive values: {counts}")
        if int(dino_scene_micro_batch_size) < 1:
            raise ValueError(
                "dino_scene_micro_batch_size must be a positive integer"
            )
        total_frames = sum(counts)
        if total_frames != vggt_images.shape[0]:
            raise ValueError(
                f"frame_counts sum to {total_frames}, but vggt_images has "
                f"{vggt_images.shape[0]} frames"
            )
        if grid_hw is not None and grid_hw.shape[0] != total_frames:
            raise ValueError(
                f"grid_hw has {grid_hw.shape[0]} rows for {total_frames} frames"
            )
        for idx, feature in vggt_multi_layer_feat.items():
            if feature.shape[0] != total_frames:
                raise ValueError(
                    f"VGGT layer {idx} has {feature.shape[0]} frames; "
                    f"expected {total_frames}"
                )

        # DINO treats images independently. Batch only this image encoder first,
        # retaining the original flattened frame order for the later scene split.
        dino_frame_chunks = []
        vggt_frame_chunks = []
        frame_offset = 0
        for scene_offset in range(
            0, len(counts), int(dino_scene_micro_batch_size)
        ):
            group_counts = counts[
                scene_offset:scene_offset + int(dino_scene_micro_batch_size)
            ]
            group_frames = sum(group_counts)
            frame_end = frame_offset + group_frames
            group_features = {
                idx: feature[frame_offset:frame_end]
                for idx, feature in vggt_multi_layer_feat.items()
            }
            dino_frames, vggt_frames = self._encode_frame_memories(
                vggt_images[frame_offset:frame_end], group_features
            )
            dino_frame_chunks.append(dino_frames)
            vggt_frame_chunks.append(vggt_frames)
            frame_offset = frame_end
        dino_frames = torch.cat(dino_frame_chunks, dim=0)
        vggt_frames = torch.cat(vggt_frame_chunks, dim=0)

        dino_scene_memories = torch.split(dino_frames, counts, dim=0)
        vggt_scene_memories = torch.split(vggt_frames, counts, dim=0)
        return torch.cat(
            [
                self._resample_scene_memories(
                    dino_scene.reshape(1, -1, dino_scene.shape[-1]),
                    vggt_scene.reshape(1, -1, vggt_scene.shape[-1]),
                )
                for dino_scene, vggt_scene in zip(
                    dino_scene_memories, vggt_scene_memories
                )
            ],
            dim=0,
        )

    def forward(self, vggt_images: Tensor, vggt_multi_layer_feat: dict,
                grid_hw: Tensor) -> Tensor:
        """
        Args:
            vggt_images: (S, 3, H, W) in [0,1] range
            vggt_multi_layer_feat: {layer_idx: (S, P, vggt_dim)}
            grid_hw: (S, 2) — (gh, gw) per frame (unused but kept for API compat)
        Returns:
            (1, num_scene_tokens, hidden_size) — fixed-length scene tokens
        """
        dino_proj, vggt_proj = self._encode_frame_memories(
            vggt_images, vggt_multi_layer_feat
        )

        # ── Flatten across frames: (S, T, D) → (1, S*T, D) ──
        dino_memory = dino_proj.reshape(1, -1, dino_proj.shape[-1])   # (1, S*T_dino, D)
        vggt_memory = vggt_proj.reshape(1, -1, vggt_proj.shape[-1])   # (1, S*P_vggt, D)

        return self._resample_scene_memories(dino_memory, vggt_memory)


# ──────────────────────────────────────────────────────────────────────
# M-RoPE helpers for Action Tokens
# ──────────────────────────────────────────────────────────────────────

def _build_action_position_ids(vlm_position_ids: Tensor, action_seq_len: int) -> Tensor:
    """Construct M-RoPE position_ids for action tokens, continuing from VLM's max position.

    VLM position_ids shape: (3, B, L_vlm) — three dims for temporal/height/width.
    For action tokens we use a flat 1D position (same value across all 3 dims),
    starting from max(vlm_position_ids) + 1.

    Returns: (3, B, L_act)
    """
    # max across all 3 dims and all seq positions → (B,)
    max_pos = vlm_position_ids.max(dim=0).values.max(dim=-1).values  # (B,)
    # Action positions: max_pos+1, max_pos+2, ..., max_pos+L_act
    offsets = torch.arange(1, action_seq_len + 1, device=vlm_position_ids.device)  # (L_act,)
    action_pos = max_pos[:, None] + offsets[None, :]  # (B, L_act)
    # Expand to (3, B, L_act) — same position across all 3 M-RoPE dims
    return action_pos.unsqueeze(0).expand(3, -1, -1).contiguous()


# ──────────────────────────────────────────────────────────────────────
# GR00T: DiT Block (self-attn + cross-attn + AdaLayerNorm + FFN)
# ──────────────────────────────────────────────────────────────────────

class AdaLayerNorm(nn.Module):
    """LayerNorm with adaptive scale/shift from timestep conditioning."""

    def __init__(self, hidden_size: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.linear = nn.Linear(cond_dim, hidden_size * 2)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """x: (B, L, H), cond: (B, cond_dim) → (B, L, H)"""
        x = self.norm(x)
        gamma, beta = self.linear(cond).unsqueeze(1).chunk(2, dim=-1)
        return x * (1 + gamma) + beta


class DiTBlock(nn.Module):
    """DiT transformer block: self-attn + cross-attn + AdaLayerNorm + SwiGLU FFN."""

    def __init__(self, hidden_size: int, num_heads: int, head_dim: int, cross_attn_dim: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner_dim = num_heads * head_dim

        # Self-attention
        self.norm1 = AdaLayerNorm(hidden_size, hidden_size)
        self.q_proj = nn.Linear(hidden_size, inner_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, inner_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, inner_dim, bias=False)
        self.o_proj = nn.Linear(inner_dim, hidden_size, bias=False)

        # Cross-attention (to VLM hidden states)
        self.norm2 = AdaLayerNorm(hidden_size, hidden_size)
        self.cross_q_proj = nn.Linear(hidden_size, inner_dim, bias=False)
        self.cross_k_proj = nn.Linear(cross_attn_dim, inner_dim, bias=False)
        self.cross_v_proj = nn.Linear(cross_attn_dim, inner_dim, bias=False)
        self.cross_o_proj = nn.Linear(inner_dim, hidden_size, bias=False)

        # FFN (SwiGLU)
        self.norm3 = AdaLayerNorm(hidden_size, hidden_size)
        intermediate = hidden_size * 4
        self.gate_proj = nn.Linear(hidden_size, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden_size, bias=False)

    def forward(self, x: Tensor, cond: Tensor, context: Tensor) -> Tensor:
        """
        Args:
            x: (B, L, H) — action sequence
            cond: (B, H) — timestep conditioning
            context: (B, L_ctx, cross_attn_dim) — VLM hidden states
        Returns: (B, L, H)
        """
        # Self-attention
        h = self.norm1(x, cond)
        B, L, _ = h.shape
        q = self.q_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(B, L, -1)
        x = x + self.o_proj(attn_out)

        # Cross-attention
        h = self.norm2(x, cond)
        L_ctx = context.shape[1]
        cq = self.cross_q_proj(h).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        ck = self.cross_k_proj(context).view(B, L_ctx, self.num_heads, self.head_dim).transpose(1, 2)
        cv = self.cross_v_proj(context).view(B, L_ctx, self.num_heads, self.head_dim).transpose(1, 2)
        cross_out = F.scaled_dot_product_attention(cq, ck, cv, is_causal=False)
        cross_out = cross_out.transpose(1, 2).reshape(B, L, -1)
        x = x + self.cross_o_proj(cross_out)

        # FFN (SwiGLU)
        h = self.norm3(x, cond)
        x = x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return x


# ──────────────────────────────────────────────────────────────────────
# VLA-Adapter: MLPResNet Head
# ──────────────────────────────────────────────────────────────────────

class MLPResNetBlock(nn.Module):
    """Single residual block: LayerNorm → Linear → GELU → Linear → residual."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        h = F.gelu(self.fc1(h))
        h = self.fc2(h)
        return x + h


class MLPResNetHead(nn.Module):
    """MLPResNet action head with cross-attention pooling over query tokens.

    Takes per-query hidden states from VLM, pools them via learned cross-attention,
    then passes through residual MLP blocks to predict actions.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_blocks: int, num_queries: int):
        super().__init__()
        self.input_proj = nn.Linear(input_dim * num_queries, hidden_dim)
        self.blocks = nn.ModuleList([
            MLPResNetBlock(hidden_dim) for _ in range(num_blocks)
        ])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, output_dim)

    def forward(self, query_hidden: Tensor) -> Tensor:
        """
        Args:
            query_hidden: (B, num_queries, input_dim) — VLM hidden states at query positions
        Returns:
            (B, output_dim) — flattened action predictions
        """
        B = query_hidden.shape[0]
        x = query_hidden.reshape(B, -1)  # (B, num_queries * input_dim)
        x = self.input_proj(x)  # (B, hidden_dim)
        for block in self.blocks:
            x = block(x)
        x = self.output_norm(x)
        return self.output_proj(x)  # (B, output_dim)


class AdapterSelfAttnBlock(nn.Module):
    """VLA-Adapter action head block: cross-attention to adapter tokens + task tokens.

    Each block receives per-layer VLM hidden states:
      - h_a: adapter query hidden states (from action queries through VLM)
      - h_t: task/vision token hidden states (from VLM)
      - p: proprioception features

    Action tokens (x) attend to [self, h_a+p, h_t] with gated task attention.
    Reference: VLA-Adapter MLPResNetBlock_Pro
    """

    def __init__(self, hidden_size: int, num_heads: int = 8):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        # Q from action tokens
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        # Self-attention K/V
        self.k_self = nn.Linear(hidden_size, hidden_size)
        self.v_self = nn.Linear(hidden_size, hidden_size)
        # Adapter cross-attention K/V (for h_a + proprio)
        self.k_adapter = nn.Linear(hidden_size, hidden_size)
        self.v_adapter = nn.Linear(hidden_size, hidden_size)
        # Task cross-attention K/V (for vision/task tokens)
        self.k_task = nn.Linear(hidden_size, hidden_size)
        self.v_task = nn.Linear(hidden_size, hidden_size)

        self.o_proj = nn.Linear(hidden_size, hidden_size)

        # Gating for task attention (zero-init → starts with no task influence)
        self.gating_factor = nn.Parameter(torch.zeros(1))

        # FFN
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )

    def forward(self, x: Tensor, h_a: Tensor, h_t: Tensor, p: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            x: (B, T, H) — action tokens
            h_a: (B, N_q, H) — adapter query hidden states from this VLM layer
            h_t: (B, N_vis, H) — task/vision hidden states from this VLM layer
            p: (B, 1, H) — proprioception features (optional)
        Returns: (B, T, H)
        """
        ratio_g = torch.tanh(self.gating_factor)

        # Concat adapter tokens with proprio
        if p is not None:
            h_adapter = torch.cat([h_a, p], dim=1)  # (B, N_q+1, H)
        else:
            h_adapter = h_a

        B, T, C = x.shape
        K_a = h_adapter.shape[1]
        K_t = h_t.shape[1]

        # Q from action tokens
        q = self.q_proj(x)
        # Self K/V
        k_self = self.k_self(x)
        v_self = self.v_self(x)
        # Adapter K/V
        k_adpt = self.k_adapter(h_adapter)
        v_adpt = self.v_adapter(h_adapter)
        # Task K/V
        k_task = self.k_task(h_t)
        v_task = self.v_task(h_t)

        # Reshape to multi-head
        def to_heads(t, L):
            return t.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        q = to_heads(q, T)
        k_self, v_self = to_heads(k_self, T), to_heads(v_self, T)
        k_adpt, v_adpt = to_heads(k_adpt, K_a), to_heads(v_adpt, K_a)
        k_task, v_task = to_heads(k_task, K_t), to_heads(v_task, K_t)

        # Attention scores: [self, adapter, task*gate]
        scale = self.head_dim ** -0.5
        attn_self = torch.matmul(q, k_self.transpose(-2, -1))
        attn_adpt = torch.matmul(q, k_adpt.transpose(-2, -1))
        attn_task = torch.matmul(q, k_task.transpose(-2, -1)) * ratio_g

        attn_scores = torch.cat([attn_self, attn_adpt, attn_task], dim=-1) * scale
        attn_weights = F.softmax(attn_scores, dim=-1)

        # Combine values
        v_combined = torch.cat([v_self, v_adpt, v_task], dim=2)
        output = torch.matmul(attn_weights, v_combined)
        output = output.transpose(1, 2).contiguous().view(B, T, C)
        output = self.o_proj(output)

        # Residual + FFN
        x = self.ffn(output + x)
        return x


# ──────────────────────────────────────────────────────────────────────
# FlowMatchingWithExpert — Top-level Model
# ──────────────────────────────────────────────────────────────────────

class FlowMatchingWithExpert(nn.Module):
    """Multi-head action expert on top of a frozen/trainable VLM.

    Supports three action head types via config.action_head_type:
    - "lingbot": Shared-attention flow matching (dual-stream, pi0.5-equivalent)
    - "gr00t": Independent DiT with cross-attention to VLM last-layer hidden states
    - "vla_adapter": Action query + MLPResNet regression head

    Training:
        loss = compute_flow_loss(vlm_inputs, robot_state, actions, dof_mask)
    Inference:
        actions = sample_actions(vlm_inputs, robot_state, n_steps=10)
    """

    def __init__(self, vlm: nn.Module, config: ActionExpertConfig):
        """
        Args:
            vlm: Qwen3VLForConditionalGeneration (pretrained, possibly frozen)
            config: ActionExpertConfig
        """
        super().__init__()
        config.flow_loss_type = str(config.flow_loss_type).strip().lower()
        if config.flow_loss_type == "auto":
            config.flow_loss_type = (
                "l1" if config.action_head_type == "lingbot" else "mse"
            )
        if config.flow_loss_type not in {"l1", "mse"}:
            raise ValueError(
                "flow_loss_type must be 'l1' or 'mse', "
                f"got {config.flow_loss_type!r}"
            )
        if (
            config.action_head_type in {"gr00t", "vla_adapter"}
            and config.flow_loss_type != "mse"
        ):
            raise ValueError(
                f"{config.action_head_type} implements MSE flow loss; "
                f"got flow_loss_type={config.flow_loss_type!r}"
            )
        config.repeated_diffusion_steps = int(config.repeated_diffusion_steps)
        if config.repeated_diffusion_steps < 1:
            raise ValueError(
                "repeated_diffusion_steps must be >= 1, got "
                f"{config.repeated_diffusion_steps}"
            )
        self.vlm = vlm
        self.action_config = config
        self.head_type = config.action_head_type
        self._action_gradient_checkpointing = False
        # Expose VLM config as self.config so HF Trainer can access eos_token_id etc.
        self.config = vlm.config
        H = config.hidden_size  # action expert hidden (e.g. 512)

        # ── DINOv2 + VGGT spatial encoder (optional, shared across head types) ──
        self.dino_encoder = None
        if config.enable_dino:
            self.dino_encoder = ActionSceneTokenizer(
                dino_model_name=config.dino_model_name,
                hidden_size=H,
                vggt_dim=config.vggt_dim,
                num_scene_tokens=config.num_scene_tokens,
                resampler_depth=config.scene_resampler_depth,
                resampler_heads=config.scene_resampler_heads,
                vggt_layer_indices=config.vggt_layer_indices,
            )

        # ── Initialize by head type ──
        if self.head_type == "lingbot":
            self._init_lingbot(config)
        elif self.head_type == "gr00t":
            self._init_gr00t(config)
        elif self.head_type == "vla_adapter":
            self._init_vla_adapter(config)
        else:
            raise ValueError(f"Unknown action_head_type: {self.head_type}")

        # Per-dataset loss logging (set externally after dataset creation)
        self.dataset_names: List[str] = []

    def _init_lingbot(self, config: ActionExpertConfig):
        """Initialize lingbot (dual-stream shared attention) components."""
        H = config.hidden_size

        # ── Action input/output projections ──
        self.action_in_proj = nn.Linear(config.max_action_dim, H)
        self.state_proj = nn.Linear(config.max_state_dim, H)
        self.action_out_proj = nn.Linear(H, config.max_action_dim)

        # ── Time embedding: sinusoidal → MLP → hidden_size ──
        self.time_embed_mlp = nn.Sequential(
            nn.Linear(config.time_embed_dim, H),
            nn.SiLU(),
            nn.Linear(H, H),
        )

        # ── Time concat into action tokens: [action_emb, time_broadcast] → fused ──
        self.action_time_mlp_in = nn.Linear(H * 2, H)
        self.action_time_mlp_out = nn.Linear(H, H)

        # ── Action expert layers (one per VLM layer) ──
        self.action_expert_layers = nn.ModuleList([
            Qwen3ActionExpertLayer(config, layer_idx=i) for i in range(config.num_layers)
        ])

        # ── Final norm ──
        self.action_final_norm = Qwen3VLTextRMSNorm(H, eps=config.rms_norm_eps)

        # Zero-init critical params
        self._reset_zero_init_lingbot()

    def _init_gr00t(self, config: ActionExpertConfig):
        """Initialize GR00T (independent DiT with cross-attention) components."""
        H = config.hidden_size
        # Resolve cross_attn_dim: 0 means auto-detect from VLM
        vlm_config = self._vlm_inner.config
        vlm_hidden = vlm_config.text_config.hidden_size if hasattr(vlm_config, 'text_config') else vlm_config.hidden_size
        cross_attn_dim = config.dit_cross_attn_dim if config.dit_cross_attn_dim > 0 else vlm_hidden

        # ── Shared flow matching components ──
        self.action_in_proj = nn.Linear(config.max_action_dim, H)
        self.state_proj = nn.Linear(config.max_state_dim, H)
        self.action_out_proj = nn.Linear(H, config.max_action_dim)

        self.time_embed_mlp = nn.Sequential(
            nn.Linear(config.time_embed_dim, H),
            nn.SiLU(),
            nn.Linear(H, H),
        )

        # ── Future planning tokens (optional) ──
        if config.num_future_tokens > 0:
            self.future_tokens = nn.Embedding(config.num_future_tokens, H)
        else:
            self.future_tokens = None

        # ── DiT blocks (interleave: even=cross-attn, odd=self-attn) ──
        self.dit_blocks = nn.ModuleList()
        for idx in range(config.dit_num_layers):
            if config.interleave_self_attention and idx % 2 == 1:
                # Self-attention layer: cross_attn_dim=H (attend to self)
                self.dit_blocks.append(DiTBlock(H, config.dit_num_heads, config.dit_head_dim, H))
            else:
                # Cross-attention layer: attend to VLM context
                self.dit_blocks.append(DiTBlock(H, config.dit_num_heads, config.dit_head_dim, cross_attn_dim))

        # ── Final norm ──
        self.action_final_norm = nn.LayerNorm(H)

        # Zero-init output projection
        nn.init.zeros_(self.action_out_proj.weight)
        nn.init.zeros_(self.action_out_proj.bias)

    def _init_vla_adapter(self, config: ActionExpertConfig):
        """Initialize VLA-Adapter: queries through VLM + action head with two-stream attention.

        Action head: action Q attend to [query KV (read-only) + action KV (self)]
        Per-layer correspondence: VLM layer i's query hidden → action head layer i's query KV.
        Dual forward for co-training: LM branch (LoRA enabled) + Action branch (LoRA frozen).
        """
        vlm_config = self._vlm_inner.config
        vlm_hidden = vlm_config.text_config.hidden_size if hasattr(vlm_config, 'text_config') else vlm_config.hidden_size
        H = config.hidden_size

        # ── Learnable action queries (zero-initialized) ──
        self.action_queries = nn.Embedding(config.num_action_queries, vlm_hidden)
        nn.init.zeros_(self.action_queries.weight)

        # ── Query KV: reuse VLM's per-layer k_proj/v_proj (same as lingbot) ──
        # No extra parameters needed — query hidden states are in VLM space,
        # projected using VLM's own attention projections.

        # ── State / proprio projection ──
        self.state_proj = nn.Linear(config.max_state_dim, vlm_hidden)

        # ── Action input/output projections ──
        self.action_in_proj = nn.Linear(config.max_action_dim, H)
        self.action_out_proj = nn.Linear(H, config.max_action_dim)

        # ── Time embedding ──
        self.time_embed_mlp = nn.Sequential(
            nn.Linear(config.time_embed_dim, H),
            nn.SiLU(),
            nn.Linear(H, H),
        )
        self.action_time_mlp_in = nn.Linear(H * 2, H)
        self.action_time_mlp_out = nn.Linear(H, H)

        # ── Action expert layers (num_layers = VLM layers) ──
        self.action_expert_layers = nn.ModuleList([
            Qwen3ActionExpertLayer(config, layer_idx=i) for i in range(config.num_layers)
        ])

        # ── Final norm ──
        self.action_final_norm = Qwen3VLTextRMSNorm(H, eps=config.rms_norm_eps)

        # Zero-init output projection only (not AdaRMSNorm gates — queries need gradient flow)
        nn.init.zeros_(self.action_out_proj.weight)
        nn.init.zeros_(self.action_out_proj.bias)
        # Initialize AdaRMSNorm gate bias to 1.0 so attention output is not masked at init.
        # This allows gradient to flow through attention to query KV from the start.
        for layer in self.action_expert_layers:
            # gate is the last 1/3 of gamma_beta_gate bias: [gamma, beta, gate]
            H_layer = layer.hidden_size
            with torch.no_grad():
                layer.input_layernorm.gamma_beta_gate.bias[H_layer*2:].fill_(1.0)
                layer.post_attention_layernorm.gamma_beta_gate.bias[H_layer*2:].fill_(1.0)

    def reset_zero_init(self):
        """Reset zero-initialized parameters (call after from_pretrained to undo _init_weights)."""
        if self.head_type == "lingbot":
            self._reset_zero_init_lingbot()
        elif self.head_type == "gr00t":
            nn.init.zeros_(self.action_out_proj.weight)
            nn.init.zeros_(self.action_out_proj.bias)
        elif self.head_type == "vla_adapter":
            nn.init.zeros_(self.action_out_proj.weight)
            nn.init.zeros_(self.action_out_proj.bias)
            nn.init.zeros_(self.action_queries.weight)
            # NOTE: do NOT zero-init AdaRMSNorm gates for vla_adapter,
            # otherwise gate=0 blocks gradient flow to queries.
        # Scene Resampler: zero-init VGGT cross_attn out_proj
        if self.dino_encoder is not None:
            self.dino_encoder.reset_zero_init()

    def _reset_zero_init_lingbot(self):
        """Reset zero-initialized parameters for lingbot head."""
        # action_out_proj: zero-init so initial prediction is zero
        nn.init.zeros_(self.action_out_proj.weight)
        nn.init.zeros_(self.action_out_proj.bias)
        # AdaRMSNorm layers: zero-init FiLM params
        for layer in self.action_expert_layers:
            layer.input_layernorm._zero_init()
            layer.post_attention_layernorm._zero_init()
        # Scene Resampler: zero-init VGGT cross_attn out_proj
        if self.dino_encoder is not None:
            self.dino_encoder.reset_zero_init()

    @property
    def device(self):
        return next(self.parameters()).device

    # ── Proxy methods for HF Trainer compatibility ──
    def gradient_checkpointing_enable(self, **kwargs):
        self._action_gradient_checkpointing = True
        self.vlm.gradient_checkpointing_enable(**kwargs)

    def gradient_checkpointing_disable(self):
        self._action_gradient_checkpointing = False
        self.vlm.gradient_checkpointing_disable()

    @property
    def is_gradient_checkpointing(self):
        return bool(
            self._action_gradient_checkpointing
            or getattr(self.vlm, 'is_gradient_checkpointing', False)
        )

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def _vlm_inner(self):
        """Resolve through PeftModel wrapping to get the underlying Qwen3VLForConditionalGeneration.
        - Bare model: self.vlm is Qwen3VLForConditionalGeneration
        - PeftModel:  self.vlm is PeftModelForCausalLM, need to unwrap to base model
        """
        vlm = self.vlm
        # Walk up until we find something with both .model and .lm_head (i.e. ForConditionalGeneration)
        if hasattr(vlm, 'base_model'):
            # PeftModel: base_model is LoraModel, base_model.model is the original model
            candidate = vlm.base_model
            if hasattr(candidate, 'model') and hasattr(candidate.model, 'lm_head'):
                return candidate.model
            # Fallback: maybe PeftModel.model is already the base model
            if hasattr(vlm, 'model') and hasattr(vlm.model, 'lm_head'):
                return vlm.model
        return vlm

    # ──────────────────────────────────────────────────────────────
    # Dual-stream forward (core)
    # ──────────────────────────────────────────────────────────────

    def _prepare_action_tokens(self, robot_state: Tensor, noisy_actions: Tensor,
                               timestep: Tensor, dino_tokens: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """Prepare action stream input embeddings and timestep conditioning.

        Args:
            robot_state: (B, max_state_dim)
            noisy_actions: (B, n_action_steps, max_action_dim)
            timestep: (B,)
            dino_tokens: (B, N_dino, hidden_size) optional DINOv2+VGGT fused tokens
        Returns:
            action_embeds: (B, [N_dino +] 1 + n_action_steps, hidden_size)
            timestep_cond: (B, hidden_size)
        """
        state_emb = self.state_proj(robot_state).unsqueeze(1)  # (B, 1, H)
        action_emb = self.action_in_proj(noisy_actions)         # (B, T, H)

        # Time embedding
        time_sinusoidal = create_sinusoidal_pos_embedding(
            timestep, self.action_config.time_embed_dim
        )  # (B, time_embed_dim)
        timestep_cond = self.time_embed_mlp(time_sinusoidal)  # (B, H)

        # Concat timestep into action token embeddings (dual path: embedding + per-layer FiLM)
        T = action_emb.shape[1]
        time_broadcast = timestep_cond.unsqueeze(1).expand(-1, T, -1)  # (B, T, H)
        action_time = torch.cat([action_emb, time_broadcast], dim=-1)   # (B, T, 2H)
        action_emb_fused = F.silu(self.action_time_mlp_in(action_time)) # (B, T, H)
        action_emb_fused = self.action_time_mlp_out(action_emb_fused)   # (B, T, H)

        # Build sequence: [dino_tokens, state, action_tokens]
        parts = []
        if dino_tokens is not None:
            parts.append(dino_tokens)
        parts.append(state_emb)
        parts.append(action_emb_fused)
        action_embeds = torch.cat(parts, dim=1)

        return action_embeds, timestep_cond

    def dual_stream_forward(
        self,
        vlm_hidden_states: Tensor,
        vlm_position_embeddings: Tuple[Tensor, Tensor],
        vlm_position_ids: Tensor,
        vlm_attention_mask: Optional[Tensor],
        vlm_key_padding_mask: Optional[Tensor],
        vlm_deepstack_visual_embeds: Optional[List[Tensor]],
        vlm_visual_pos_masks: Optional[Tensor],
        action_hidden: Tensor,
        timestep_cond: Tensor,
        action_context_mask: Optional[Tensor] = None,
        use_ki: bool = True,
        action_repeat_factor: int = 1,
        action_sample_indices: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Run N-layer interleaved VLM + Action Expert forward.

        VLM runs through its native layer.forward() (flash_attention_2), ensuring
        hidden states match standard VLM training exactly. K/V for the action expert
        are extracted via a lightweight extra projection (k_proj + k_norm + RoPE,
        v_proj) — negligible overhead vs full attention + MLP.

        Returns:
            (vlm_hidden_states, action_hidden): final hidden states for both streams
        """
        vlm_layers = self._vlm_inner.model.language_model.layers
        action_layers = self.action_expert_layers
        reuse_vlm_action_kv = bool(
            getattr(self, "_spavla_reuse_vlm_action_kv", False)
        )
        action_repeat_factor = int(action_repeat_factor)
        if action_repeat_factor < 1:
            raise ValueError(
                "action_repeat_factor must be >= 1, got "
                f"{action_repeat_factor}"
            )
        vlm_batch_size = int(vlm_hidden_states.shape[0])
        if action_sample_indices is not None:
            if (
                action_sample_indices.ndim != 1
                or action_sample_indices.dtype != torch.long
                or action_sample_indices.numel() < 1
            ):
                raise ValueError(
                    "action_sample_indices must be a non-empty 1-D long tensor"
                )
            action_vlm_position_ids = vlm_position_ids.index_select(
                1, action_sample_indices
            )
            action_base_batch_size = int(action_sample_indices.numel())
        else:
            action_vlm_position_ids = vlm_position_ids
            action_base_batch_size = vlm_batch_size
        expected_action_batch = action_base_batch_size * action_repeat_factor
        if action_hidden.shape[0] != expected_action_batch:
            raise ValueError(
                "LingBot action batch must equal VLM batch times flow repeats: "
                f"{action_hidden.shape[0]} != {vlm_batch_size} * "
                f"{action_repeat_factor}"
            )
        if timestep_cond.shape[0] != expected_action_batch:
            raise ValueError(
                "timestep batch does not match repeated action batch: "
                f"{timestep_cond.shape[0]} != {expected_action_batch}"
            )

        # Compute M-RoPE for action tokens using VLM's rotary_emb
        action_seq_len = action_hidden.shape[1]
        action_position_ids = _build_action_position_ids(
            action_vlm_position_ids, action_seq_len
        )
        action_position_ids = repeat_batch_for_flow_draws(
            action_position_ids,
            action_repeat_factor,
            batch_dim=1,
        )
        rotary_emb = self._vlm_inner.model.language_model.rotary_emb
        action_cos, action_sin = rotary_emb(action_hidden, action_position_ids)

        vlm_cos, vlm_sin = vlm_position_embeddings
        action_key_mask = (
            action_context_mask
            if action_context_mask is not None
            else vlm_key_padding_mask
        )
        if action_context_mask is not None and vlm_key_padding_mask is not None:
            if action_context_mask.shape != vlm_key_padding_mask.shape:
                raise ValueError(
                    "action_context_mask must match VLM attention_mask; got "
                    f"{tuple(action_context_mask.shape)} vs "
                    f"{tuple(vlm_key_padding_mask.shape)}"
                )
            action_key_mask = action_context_mask.to(dtype=torch.bool) & (
                vlm_key_padding_mask.to(dtype=torch.bool)
            )
        if action_key_mask is not None and action_sample_indices is not None:
            action_key_mask = action_key_mask.index_select(
                0, action_sample_indices
            )
        action_attention_mask = build_action_key_padding_mask(
            action_key_mask,
            action_seq_len,
        )
        if action_attention_mask is not None:
            action_attention_mask = repeat_batch_for_flow_draws(
                action_attention_mask,
                action_repeat_factor,
            )

        for layer_idx in range(len(vlm_layers)):
            vlm_layer = vlm_layers[layer_idx]
            action_layer = action_layers[layer_idx]

            vlm_attn = vlm_layer.self_attn
            if reuse_vlm_action_kv:
                k_has_lora = _is_unmerged_vanilla_lora_projection(
                    vlm_attn.k_proj
                )
                v_has_lora = _is_unmerged_vanilla_lora_projection(
                    vlm_attn.v_proj
                )
                if k_has_lora != v_has_lora:
                    raise RuntimeError(
                        "VLM K/V projections must use the same LoRA mode"
                    )
                if k_has_lora:
                    # Preserve the legacy stochastic contract: action K and V
                    # consume their own LoRA dropout masks before native Qwen
                    # consumes its Q/K/V masks.  Only the expensive base K/V
                    # GEMMs are shared between the two paths.
                    vlm_normed = vlm_layer.input_layernorm(vlm_hidden_states)
                    B_vlm, L_vlm = vlm_normed.shape[:2]
                    hidden_shape_kv = (
                        B_vlm,
                        L_vlm,
                        -1,
                        vlm_attn.head_dim,
                    )
                    base_k = vlm_attn.k_proj.base_layer(vlm_normed)
                    action_k_projection = _add_lora_to_projection_base(
                        vlm_attn.k_proj,
                        vlm_normed,
                        base_k,
                    )
                    base_v = vlm_attn.v_proj.base_layer(vlm_normed)
                    action_v_projection = _add_lora_to_projection_base(
                        vlm_attn.v_proj,
                        vlm_normed,
                        base_v,
                    )
                    vlm_k = vlm_attn.k_norm(
                        action_k_projection.view(hidden_shape_kv)
                    )
                    vlm_v = action_v_projection.view(hidden_shape_kv)
                    vlm_k_t = vlm_k.transpose(1, 2)
                    vlm_k_t, _ = _apply_rotary_pos_emb(
                        vlm_k_t,
                        vlm_k_t,
                        vlm_cos,
                        vlm_sin,
                    )
                    vlm_k = vlm_k_t.transpose(1, 2)
                    vlm_hidden_states = vlm_layer(
                        vlm_hidden_states,
                        position_embeddings=vlm_position_embeddings,
                        attention_mask=vlm_attention_mask,
                        spavla_precomputed_kv_base=(base_k, base_v),
                    )
                else:
                    layer_result = vlm_layer(
                        vlm_hidden_states,
                        position_embeddings=vlm_position_embeddings,
                        attention_mask=vlm_attention_mask,
                        spavla_return_action_kv=True,
                    )
                    if not isinstance(layer_result, tuple) or len(layer_result) != 3:
                        raise RuntimeError(
                            "reuse_vlm_action_kv requires the optimized "
                            "SpaVLA Qwen3-VL runtime"
                        )
                    vlm_hidden_states, vlm_k, vlm_v = layer_result
            else:
                # Legacy path: recompute the same normalized K/V that the native
                # Qwen layer produces immediately below.
                vlm_normed = vlm_layer.input_layernorm(vlm_hidden_states)
                B_vlm, L_vlm = vlm_normed.shape[:2]
                hidden_shape_kv = (B_vlm, L_vlm, -1, vlm_attn.head_dim)

                vlm_k = vlm_attn.k_norm(
                    vlm_attn.k_proj(vlm_normed).view(hidden_shape_kv)
                )
                vlm_v = vlm_attn.v_proj(vlm_normed).view(hidden_shape_kv)

                # Apply RoPE to K (V doesn't get RoPE)
                vlm_k_t = vlm_k.transpose(1, 2)  # (B, H_kv, L, D)
                vlm_k_t, _ = _apply_rotary_pos_emb(
                    vlm_k_t, vlm_k_t, vlm_cos, vlm_sin
                )
                vlm_k = vlm_k_t.transpose(1, 2)  # (B, L, H_kv, D)

                # VLM native forward (flash_attention_2, identical to training)
                vlm_hidden_states = vlm_layer(
                    vlm_hidden_states,
                    position_embeddings=vlm_position_embeddings,
                    attention_mask=vlm_attention_mask,
                )

            if action_sample_indices is not None:
                action_vlm_k = vlm_k.index_select(0, action_sample_indices)
                action_vlm_v = vlm_v.index_select(0, action_sample_indices)
            else:
                action_vlm_k = vlm_k
                action_vlm_v = vlm_v
            vlm_k_for_action, vlm_v_for_action = apply_knowledge_isolation(
                action_vlm_k,
                action_vlm_v,
                use_ki,
            )

            # DeepStack injection (VLM only)
            if vlm_deepstack_visual_embeds is not None and layer_idx in range(len(vlm_deepstack_visual_embeds)):
                vlm_hidden_states = self._deepstack_process(
                    vlm_hidden_states, vlm_visual_pos_masks,
                    vlm_deepstack_visual_embeds[layer_idx],
                )

            def action_layer_forward(
                hidden_states,
                time_condition,
                base_vlm_k,
                base_vlm_v,
                rotary_cos,
                rotary_sin,
                _action_layer=action_layer,
            ):
                return _lingbot_action_layer_forward(
                    action_layer=_action_layer,
                    action_hidden=hidden_states,
                    timestep_cond=time_condition,
                    vlm_k=base_vlm_k,
                    vlm_v=base_vlm_v,
                    action_cos=rotary_cos,
                    action_sin=rotary_sin,
                    action_attention_mask=action_attention_mask,
                    action_repeat_factor=action_repeat_factor,
                )

            # Recompute only the expanded action branch.  The VLM and scene
            # encoders still execute once per real sample, and base (B-sized)
            # VLM K/V are checkpoint inputs rather than materialized B*R K/V.
            if (
                action_repeat_factor > 1
                and self.training
                and self._action_gradient_checkpointing
            ):
                action_hidden = torch_checkpoint(
                    action_layer_forward,
                    action_hidden,
                    timestep_cond,
                    vlm_k_for_action,
                    vlm_v_for_action,
                    action_cos,
                    action_sin,
                    use_reentrant=False,
                )
            else:
                action_hidden = action_layer_forward(
                    action_hidden,
                    timestep_cond,
                    vlm_k_for_action,
                    vlm_v_for_action,
                    action_cos,
                    action_sin,
                )

        # Final norms
        vlm_hidden_states = self._vlm_inner.model.language_model.norm(vlm_hidden_states)
        action_hidden = self.action_final_norm(action_hidden)

        return vlm_hidden_states, action_hidden

    @staticmethod
    def _deepstack_process(hidden_states, visual_pos_masks, visual_embeds):
        visual_pos_masks = visual_pos_masks.to(hidden_states.device)
        visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
        local_this = hidden_states[visual_pos_masks, :].clone() + visual_embeds
        hidden_states[visual_pos_masks, :] = local_this
        return hidden_states

    # ──────────────────────────────────────────────────────────────
    # Inference-only: VLM KV Cache + Action-Expert-Only Forward
    # ──────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _cache_vlm_kv(
        self,
        vlm_hidden_states: Tensor,
        vlm_position_embeddings: Tuple[Tensor, Tensor],
        vlm_attention_mask: Optional[Tensor],
        vlm_deepstack_visual_embeds: Optional[List[Tensor]],
        vlm_visual_pos_masks: Optional[Tensor],
    ) -> List[Tuple[Tensor, Tensor]]:
        """Run full VLM decoder forward once, caching post-RoPE (K, V) per layer.

        Uses native vlm_layer.forward() (flash_attention_2) for correct hidden states.
        K/V extracted via lightweight extra projection for action expert use.

        Returns:
            cached_kv: List of (vlm_k, vlm_v) per layer, each (B, L_vlm, H_kv, D)
                       post-RoPE K, V ready for concat with action KV.
        """
        vlm_layers = self._vlm_inner.model.language_model.layers
        vlm_cos, vlm_sin = vlm_position_embeddings
        cached_kv: List[Tuple[Tensor, Tensor]] = []

        for layer_idx, vlm_layer in enumerate(vlm_layers):
            # Extract K/V for action expert (lightweight projection)
            vlm_attn = vlm_layer.self_attn
            vlm_normed = vlm_layer.input_layernorm(vlm_hidden_states)
            B_vlm, L_vlm = vlm_normed.shape[:2]
            hidden_shape_kv = (B_vlm, L_vlm, -1, vlm_attn.head_dim)

            vlm_k = vlm_attn.k_norm(vlm_attn.k_proj(vlm_normed).view(hidden_shape_kv))
            vlm_v = vlm_attn.v_proj(vlm_normed).view(hidden_shape_kv)

            # Apply RoPE to K
            vlm_k_t = vlm_k.transpose(1, 2)
            vlm_k_t, _ = _apply_rotary_pos_emb(vlm_k_t, vlm_k_t, vlm_cos, vlm_sin)
            vlm_k = vlm_k_t.transpose(1, 2)

            cached_kv.append((vlm_k, vlm_v))

            # VLM native forward (flash_attention_2)
            vlm_hidden_states = vlm_layer(
                vlm_hidden_states,
                position_embeddings=vlm_position_embeddings,
                attention_mask=vlm_attention_mask,
            )

            # DeepStack injection
            if vlm_deepstack_visual_embeds is not None and layer_idx in range(len(vlm_deepstack_visual_embeds)):
                vlm_hidden_states = self._deepstack_process(
                    vlm_hidden_states, vlm_visual_pos_masks,
                    vlm_deepstack_visual_embeds[layer_idx],
                )

        return cached_kv

    @torch.no_grad()
    def _action_expert_forward(
        self,
        cached_vlm_kv: List[Tuple[Tensor, Tensor]],
        vlm_position_ids: Tensor,
        action_hidden: Tensor,
        timestep_cond: Tensor,
        vlm_key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Run only the action expert layers using cached VLM KV.

        Args:
            cached_vlm_kv: per-layer (vlm_k, vlm_v), post-RoPE
            vlm_position_ids: (3, B, L_vlm) for building action positions
            action_hidden: (B, L_act, H_act) action embeddings
            timestep_cond: (B, H_act)

        Returns:
            action_hidden: (B, L_act, H_act) after all layers + final norm
        """
        action_layers = self.action_expert_layers

        # Compute M-RoPE for action tokens
        action_seq_len = action_hidden.shape[1]
        action_position_ids = _build_action_position_ids(vlm_position_ids, action_seq_len)
        rotary_emb = self._vlm_inner.model.language_model.rotary_emb
        action_cos, action_sin = rotary_emb(action_hidden, action_position_ids)
        action_attention_mask = build_action_key_padding_mask(
            vlm_key_padding_mask,
            action_seq_len,
        )

        for layer_idx in range(len(action_layers)):
            action_layer = action_layers[layer_idx]
            vlm_k, vlm_v = cached_vlm_kv[layer_idx]

            # Action compute Q,K,V
            act_q, act_k, act_v, act_gate = action_layer.compute_qkv(action_hidden, timestep_cond)
            # Apply M-RoPE to action Q,K
            act_q_t = act_q.transpose(1, 2)
            act_k_t = act_k.transpose(1, 2)
            act_q_t, act_k_t = _apply_rotary_pos_emb(act_q_t, act_k_t, action_cos, action_sin)
            act_q = act_q_t.transpose(1, 2)
            act_k = act_k_t.transpose(1, 2)

            # Concat cached VLM KV + action KV
            act_num_kv_groups = action_layer.num_heads // action_layer.num_kv_heads
            full_k = torch.cat([vlm_k, act_k], dim=1)
            full_v = torch.cat([vlm_v, act_v], dim=1)

            # Attention
            act_q_attn = act_q.transpose(1, 2)
            full_k_attn = full_k.transpose(1, 2)
            full_v_attn = full_v.transpose(1, 2)
            full_k_attn = _repeat_kv(full_k_attn, act_num_kv_groups)
            full_v_attn = _repeat_kv(full_v_attn, act_num_kv_groups)

            B_act, L_act = action_hidden.shape[:2]
            act_attn_out = F.scaled_dot_product_attention(
                act_q_attn, full_k_attn, full_v_attn,
                attn_mask=action_attention_mask, is_causal=False,
                dropout_p=0.0,
            )
            act_attn_out = act_attn_out.transpose(1, 2).reshape(B_act, L_act, -1).contiguous()

            # Post-attention (gated residual + MLP)
            action_hidden = action_layer.post_attn(action_hidden, act_attn_out, act_gate, timestep_cond)

        action_hidden = self.action_final_norm(action_hidden)
        return action_hidden

    # ──────────────────────────────────────────────────────────────
    # VLM embedding preparation (reuse VLM's own forward logic)
    # ──────────────────────────────────────────────────────────────

    def _prepare_vlm_embeddings(self, vlm_inputs: dict):
        """Run VLM's full visual + embedding pipeline, stopping before the decoder loop.

        Uses return_before_decoder=True to delegate all visual processing (VGGT, CameraFiLM,
        merger, deepstack, RoPE) to the VLM's own forward, then intercepts before decoder layers.

        Returns:
            vlm_hidden_states: (B, L, vlm_H)
            position_embeddings: (cos, sin) for M-RoPE
            position_ids: (3, B, L) for M-RoPE
            attention_mask: causal mask
            deepstack_visual_embeds: list or None
            visual_pos_masks: tensor or None
            vggt_multi_layer_feat: dict or None — {layer_idx: (S, P, 2048)}
            vggt_images: (S, 3, H, W) or None
            vggt_grid_hw: (S, 2) or None
        """
        prepared = self._vlm_inner.model(
            return_before_decoder=True,
            **vlm_inputs,
        )
        return (
            prepared["hidden_states"],
            prepared["position_embeddings"],
            prepared["position_ids"],
            prepared["attention_mask"],
            prepared["deepstack_visual_embeds"],
            prepared["visual_pos_masks"],
            prepared.get("vggt_multi_layer_feat"),
            prepared.get("vggt_images"),
            prepared.get("vggt_grid_hw"),
        )

    def _vggt_frame_counts_from_inputs(self, vlm_inputs: dict):
        """Prefer the CPU sidecar when the strict fast path is enabled."""

        metadata = self._strict_cpu_metadata(vlm_inputs)
        if metadata is None and getattr(
            self, "_spavla_compact_action_batch", False
        ):
            raw_metadata = vlm_inputs.get("spavla_cpu_metadata")
            if isinstance(raw_metadata, dict):
                metadata = raw_metadata
        if metadata is not None:
            frame_counts = metadata.get("vggt_n_image_frames")
            if frame_counts is not None:
                return tuple(int(count) for count in frame_counts)
        return vlm_inputs.get("vggt_n_image_frames")

    @staticmethod
    def _select_scene_batch(
        vggt_multi_layer_feat,
        vggt_images,
        vggt_grid_hw,
        frame_counts,
        sample_indices: Sequence[int],
    ):
        """Select complete scenes without mixing or reordering their frames."""

        counts = [int(count) for count in frame_counts]
        indices = [int(index) for index in sample_indices]
        if not counts or any(count <= 0 for count in counts):
            raise ValueError(f"frame_counts must contain positive values: {counts}")
        if not indices or len(set(indices)) != len(indices):
            raise ValueError(
                "compact scene sample indices must be non-empty and unique"
            )
        if any(index < 0 or index >= len(counts) for index in indices):
            raise ValueError(
                f"scene sample indices {indices} are outside batch size "
                f"{len(counts)}"
            )
        total_frames = sum(counts)
        if vggt_images is None or vggt_multi_layer_feat is None:
            return (
                vggt_multi_layer_feat,
                vggt_images,
                vggt_grid_hw,
                tuple(counts[index] for index in indices),
            )
        if int(vggt_images.shape[0]) != total_frames:
            raise ValueError(
                f"frame_counts sum to {total_frames}, but vggt_images has "
                f"{vggt_images.shape[0]} frames"
            )

        offsets = [0]
        for count in counts:
            offsets.append(offsets[-1] + count)
        flat_indices = [
            frame
            for sample_index in indices
            for frame in range(offsets[sample_index], offsets[sample_index + 1])
        ]
        gather = torch.tensor(
            flat_indices, device=vggt_images.device, dtype=torch.long
        )
        selected_images = vggt_images.index_select(0, gather)
        selected_features = {
            layer: feature.index_select(0, gather.to(feature.device))
            for layer, feature in vggt_multi_layer_feat.items()
        }
        selected_grid = (
            vggt_grid_hw.index_select(0, gather.to(vggt_grid_hw.device))
            if vggt_grid_hw is not None
            else None
        )
        return (
            selected_features,
            selected_images,
            selected_grid,
            tuple(counts[index] for index in indices),
        )

    def _strict_cpu_metadata(self, vlm_inputs: dict):
        if not getattr(self, "_spavla_enable_strict_fastpath", False):
            return None
        metadata = vlm_inputs.get("spavla_cpu_metadata")
        return metadata if isinstance(metadata, dict) else None

    @staticmethod
    def _metadata_id_set(metadata, key: str):
        if metadata is None or key not in metadata:
            return None
        return frozenset(int(value) for value in metadata[key])

    def _batch_has_real_actions(
        self,
        robot_state,
        actions,
        dof_mask,
        metadata,
    ) -> bool:
        if robot_state is None or actions is None or dof_mask is None:
            return False
        if metadata is not None and "has_real_actions" in metadata:
            return bool(metadata["has_real_actions"])
        return bool(dof_mask.sum() > 0)

    # ──────────────────────────────────────────────────────────────
    # DINOv2 + VGGT token encoding
    # ──────────────────────────────────────────────────────────────

    def _encode_dino_tokens(
        self,
        vggt_multi_layer_feat,
        vggt_images,
        vggt_grid_hw,
        vggt_n_image_frames=None,
        expected_batch_size: int | None = None,
    ):
        """Encode scene tokens via ActionSceneTokenizer (Perceiver Resampler).

        Args:
            vggt_multi_layer_feat: {layer_idx: (S, P, 2048)} or None
            vggt_images: (S, 3, H, W) or None
            vggt_grid_hw: (S, 2) or None
            vggt_n_image_frames: (B,) frame counts per sample, or None
        Returns:
            dino_tokens: (B, num_scene_tokens, H) or None
        """
        if self.dino_encoder is None or vggt_multi_layer_feat is None or vggt_images is None:
            return None

        if vggt_n_image_frames is None:
            if expected_batch_size is not None and int(expected_batch_size) != 1:
                raise ValueError(
                    "A multi-sample DINO/VGGT batch requires "
                    "vggt_n_image_frames; refusing to merge unrelated scenes"
                )
            return self.dino_encoder(
                vggt_images, vggt_multi_layer_feat, vggt_grid_hw
            )

        if torch.is_tensor(vggt_n_image_frames):
            frame_counts = vggt_n_image_frames.detach().cpu().tolist()
        else:
            frame_counts = list(vggt_n_image_frames)
        frame_counts = [int(count) for count in frame_counts]
        if expected_batch_size is not None and len(frame_counts) != int(
            expected_batch_size
        ):
            raise ValueError(
                f"vggt_n_image_frames describes {len(frame_counts)} scenes, "
                f"but the action batch has {expected_batch_size} samples"
            )

        # Fast path: DINO batches independent images. Scene membership is
        # restored from frame_counts before each sample gets its own resampler
        # call; resampler attention is never shared across robot samples.
        dino_scene_micro_batch_size = int(
            self.action_config.dino_scene_micro_batch_size
        )
        if dino_scene_micro_batch_size < 1:
            raise ValueError(
                "dino_scene_micro_batch_size must be a positive integer"
            )
        if len(frame_counts) > 1 and dino_scene_micro_batch_size > 1:
            return self.dino_encoder.forward_scenes(
                vggt_images,
                vggt_multi_layer_feat,
                vggt_grid_hw,
                frame_counts,
                dino_scene_micro_batch_size,
            )

        # Legacy path: run one complete DINO+resampler graph per sample.
        if len(frame_counts) > 1:
            img_splits = torch.split(vggt_images, frame_counts, dim=0)
            hw_splits = torch.split(vggt_grid_hw, frame_counts, dim=0)
            feat_splits = {
                idx: torch.split(feat, frame_counts, dim=0)
                for idx, feat in vggt_multi_layer_feat.items()
            }
            per_sample_tokens = []
            for i in range(len(frame_counts)):
                feat_i = {idx: feat_splits[idx][i] for idx in vggt_multi_layer_feat}
                tokens_i = self.dino_encoder(img_splits[i], feat_i, hw_splits[i])  # (1, N_q, H)
                per_sample_tokens.append(tokens_i)
            return torch.cat(per_sample_tokens, dim=0)  # (B, N_q, H)

        # One explicitly-described scene.
        return self.dino_encoder(vggt_images, vggt_multi_layer_feat, vggt_grid_hw)  # (1, N_q, H)

    # ──────────────────────────────────────────────────────────────
    # Flow Matching Loss
    # ──────────────────────────────────────────────────────────────

    def compute_flow_loss(
        self,
        vlm_inputs: dict,
        robot_state: Tensor,
        actions: Tensor,
        dof_mask: Optional[Tensor] = None,
        use_ki: bool = True,
        action_context_mask: Optional[Tensor] = None,
        action_sample_indices: Optional[Tensor] = None,
        action_sample_indices_cpu: Optional[Sequence[int]] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Compute the configured flow-matching loss.

        Args:
            vlm_inputs: dict with input_ids, attention_mask, pixel_values, etc.
            robot_state: (B, max_state_dim)
            actions: (B, n_action_steps, max_action_dim) — ground truth actions
            dof_mask: (B, max_action_dim) — 1 for valid DOFs, 0 for padding
            use_ki: if True, detach VLM K/V used by the action expert

        Returns:
            (flow_loss, vlm_out): flow_loss scalar + VLM final hidden states for LM loss reuse
        """
        B = actions.shape[0]
        full_batch_size = B
        repeats = int(self.action_config.repeated_diffusion_steps)
        device = actions.device
        dtype = actions.dtype

        # Keep R=1 on the exact historical RNG/tensor path.  For R>1, each
        # sample gets independent (t, noise) draws in sample-major order.
        if repeats == 1:
            flow_actions = actions
            t = sample_beta(
                self.action_config.time_alpha,
                self.action_config.time_beta,
                B,
                device,
            ).to(dtype)
            noise = torch.randn_like(actions)
        else:
            flow_actions = repeat_batch_for_flow_draws(actions, repeats)
            t = sample_beta(
                self.action_config.time_alpha,
                self.action_config.time_beta,
                B * repeats,
                device,
            ).to(dtype)
            noise = torch.randn_like(flow_actions)
        # Sample time ~ Beta(alpha, beta), clipped to [0.001, 0.999].
        t = t * 0.999 + 0.001

        # Straight-line interpolation (standard form, sigma_min handled by time clip)
        t_expanded = t[:, None, None]  # (B, 1, 1)
        x_t = t_expanded * noise + (1 - t_expanded) * flow_actions
        u_t = noise - flow_actions  # target velocity

        # Prepare VLM embeddings
        vlm_hidden, position_embeddings, position_ids, causal_mask, deepstack_embeds, visual_pos_masks, \
            vggt_multi_layer_feat, vggt_images, vggt_grid_hw = self._prepare_vlm_embeddings(vlm_inputs)

        compacted = action_sample_indices is not None
        if compacted:
            if (
                action_sample_indices.ndim != 1
                or action_sample_indices.dtype != torch.long
                or action_sample_indices.numel() < 1
            ):
                raise ValueError(
                    "action_sample_indices must be a non-empty 1-D long tensor"
                )
            if action_sample_indices_cpu is None:
                action_sample_indices_cpu = tuple(
                    int(value)
                    for value in action_sample_indices.detach().cpu().tolist()
                )
            else:
                action_sample_indices_cpu = tuple(
                    int(value) for value in action_sample_indices_cpu
                )
            if len(action_sample_indices_cpu) != int(
                action_sample_indices.numel()
            ):
                raise ValueError(
                    "CPU and tensor action sample indices disagree in length"
                )

        # Encode DINOv2+VGGT tokens for the action expert.  VGGT itself remains
        # full-batch because the VLM consumes it; only its already-produced
        # per-scene features and DINO images are selected here.
        vggt_n_image_frames = self._vggt_frame_counts_from_inputs(vlm_inputs)
        dino_expected_batch_size = B
        if compacted and vggt_n_image_frames is not None:
            (
                vggt_multi_layer_feat,
                vggt_images,
                vggt_grid_hw,
                vggt_n_image_frames,
            ) = self._select_scene_batch(
                vggt_multi_layer_feat,
                vggt_images,
                vggt_grid_hw,
                vggt_n_image_frames,
                action_sample_indices_cpu,
            )
            dino_expected_batch_size = len(action_sample_indices_cpu)
        dino_tokens = self._encode_dino_tokens(
            vggt_multi_layer_feat,
            vggt_images,
            vggt_grid_hw,
            vggt_n_image_frames,
            expected_batch_size=dino_expected_batch_size,
        )
        if dino_tokens is not None:
            if dino_tokens.shape[0] == 1:
                dino_tokens = dino_tokens.expand(
                    dino_expected_batch_size, -1, -1
                )

        if compacted:
            if repeats == 1:
                draw_indices = action_sample_indices
            else:
                draw_offsets = torch.arange(
                    repeats,
                    device=action_sample_indices.device,
                    dtype=torch.long,
                )
                draw_indices = (
                    action_sample_indices[:, None] * repeats
                    + draw_offsets[None, :]
                ).reshape(-1)
            # Draw t/noise for the full legacy batch first, then select. This
            # preserves both RNG consumption and the draws assigned to every
            # active sample while removing only masked action compute.
            flow_actions = flow_actions.index_select(0, draw_indices)
            t = t.index_select(0, draw_indices)
            noise = noise.index_select(0, draw_indices)
            x_t = x_t.index_select(0, draw_indices)
            u_t = u_t.index_select(0, draw_indices)
            robot_state = robot_state.index_select(0, action_sample_indices)
            actions = actions.index_select(0, action_sample_indices)
            if dof_mask is not None:
                dof_mask = dof_mask.index_select(0, action_sample_indices)
            # dino_tokens were already selected scene-by-scene above.
            B = int(action_sample_indices.numel())

        # Repeat only already-encoded per-sample conditions.  QwenViT, VGGT,
        # DINO, and the VLM embedding pipeline remain at the distinct batch B.
        action_robot_state = repeat_batch_for_flow_draws(robot_state, repeats)
        action_dino_tokens = (
            repeat_batch_for_flow_draws(dino_tokens, repeats)
            if dino_tokens is not None
            else None
        )

        # Prepare action tokens
        action_embeds, timestep_cond = self._prepare_action_tokens(
            action_robot_state,
            x_t,
            t,
            dino_tokens=action_dino_tokens,
        )

        # Dual-stream forward
        vlm_out, action_out = self.dual_stream_forward(
            vlm_hidden_states=vlm_hidden,
            vlm_position_embeddings=position_embeddings,
            vlm_position_ids=position_ids,
            vlm_attention_mask=causal_mask,
            vlm_key_padding_mask=vlm_inputs.get("attention_mask"),
            action_context_mask=action_context_mask,
            vlm_deepstack_visual_embeds=deepstack_embeds,
            vlm_visual_pos_masks=visual_pos_masks,
            action_hidden=action_embeds,
            timestep_cond=timestep_cond,
            use_ki=use_ki,
            action_repeat_factor=repeats,
            action_sample_indices=action_sample_indices,
        )

        # Extract action tokens (skip dino tokens + state token)
        n_prefix = 1  # state token
        if action_dino_tokens is not None:
            n_prefix += action_dino_tokens.shape[1]
        action_pred_hidden = action_out[:, n_prefix:, :]
        v_t = self.action_out_proj(action_pred_hidden)

        # Explicit L1/MSE pointwise objective with optional dof_mask.
        loss_raw = flow_matching_pointwise_loss(
            v_t,
            u_t,
            self.action_config.flow_loss_type,
        )  # (B, T, D)
        loss, per_sample, per_dim_loss, per_horizon_loss = (
            reduce_repeated_flow_matching_loss(
                loss_raw,
                dof_mask,
                base_batch_size=B,
                repeats=repeats,
            )
        )

        if compacted:
            full_per_sample = per_sample.new_zeros(full_batch_size)
            full_per_sample = full_per_sample.index_copy(
                0, action_sample_indices, per_sample
            )
            per_sample = full_per_sample

        return loss, vlm_out, per_sample, per_dim_loss, per_horizon_loss

    # ──────────────────────────────────────────────────────────────
    # Inference: Euler Integration
    # ──────────────────────────────────────────────────────────────

    @torch.no_grad()
    def sample_actions(
        self,
        vlm_inputs: dict,
        robot_state: Tensor,
        n_steps: Optional[int] = None,
    ) -> Tensor:
        """Generate actions. Dispatches by head_type.

        Args:
            vlm_inputs: dict with input_ids, attention_mask, pixel_values, etc.
            robot_state: (B, max_state_dim)
            n_steps: number of Euler steps (default: config.num_inference_steps)

        Returns:
            actions: (B, n_action_steps, max_action_dim)
        """
        if self.head_type == "lingbot":
            return self._sample_actions_lingbot(vlm_inputs, robot_state, n_steps)
        elif self.head_type == "gr00t":
            return self._sample_actions_gr00t(vlm_inputs, robot_state, n_steps)
        elif self.head_type == "vla_adapter":
            return self._sample_actions_vla_adapter(vlm_inputs, robot_state)
        else:
            raise ValueError(f"Unknown action_head_type: {self.head_type}")

    @torch.no_grad()
    def _sample_actions_lingbot(
        self,
        vlm_inputs: dict,
        robot_state: Tensor,
        n_steps: Optional[int] = None,
    ) -> Tensor:
        """Generate actions via Euler integration of the learned flow (lingbot).

        Uses VLM KV caching: VLM forward runs once, ODE loop only runs action expert.
        """
        n_steps = n_steps or self.action_config.num_inference_steps
        B = robot_state.shape[0]
        device = robot_state.device
        dtype = robot_state.dtype

        # Start from pure noise
        x_t = torch.randn(B, self.action_config.n_action_steps, self.action_config.max_action_dim,
                           device=device, dtype=dtype)

        # Phase 1: VLM forward once — cache per-layer KV
        vlm_hidden, position_embeddings, position_ids, causal_mask, deepstack_embeds, visual_pos_masks, \
            vggt_multi_layer_feat, vggt_images, vggt_grid_hw = self._prepare_vlm_embeddings(vlm_inputs)

        # Encode DINOv2+VGGT tokens once (reused across ODE steps)
        vggt_n_image_frames = self._vggt_frame_counts_from_inputs(vlm_inputs)
        dino_tokens = self._encode_dino_tokens(
            vggt_multi_layer_feat,
            vggt_images,
            vggt_grid_hw,
            vggt_n_image_frames,
            expected_batch_size=B,
        )
        if dino_tokens is not None:
            if dino_tokens.shape[0] == 1:
                dino_tokens = dino_tokens.expand(B, -1, -1)

        cached_vlm_kv = self._cache_vlm_kv(
            vlm_hidden, position_embeddings, causal_mask,
            deepstack_embeds, visual_pos_masks,
        )

        # Phase 2: ODE loop — only action expert forward
        dt = -1.0 / n_steps
        t_scalar = 1.0

        # Number of prefix tokens to skip when extracting action predictions
        n_prefix = 1  # state token
        if dino_tokens is not None:
            n_prefix += dino_tokens.shape[1]

        for step in range(n_steps):
            t = torch.full((B,), t_scalar, device=device, dtype=dtype)

            # Prepare action tokens from current x_t
            action_embeds, timestep_cond = self._prepare_action_tokens(robot_state, x_t, t, dino_tokens=dino_tokens)

            # Action expert forward with cached VLM KV
            action_out = self._action_expert_forward(
                cached_vlm_kv, position_ids, action_embeds, timestep_cond,
                vlm_key_padding_mask=vlm_inputs.get("attention_mask"),
            )

            # Predict velocity
            action_pred_hidden = action_out[:, n_prefix:, :]
            v_t = self.action_out_proj(action_pred_hidden)

            # Euler step: x_{t+dt} = x_t + dt * v_t
            x_t = x_t + dt * v_t
            t_scalar += dt

        return x_t

    # ──────────────────────────────────────────────────────────────
    # Forward (for Trainer compatibility)
    # ──────────────────────────────────────────────────────────────

    def forward(self, **kwargs) -> Tensor:
        """Forward for HuggingFace Trainer. Dispatches by head_type.

        Expects kwargs to contain:
            - Standard VLM inputs (input_ids, attention_mask, pixel_values, etc.)
            - robot_state: (B, max_state_dim)
            - actions: (B, n_action_steps, max_action_dim)
            - dof_mask: (B, max_action_dim), optional
            - labels: (B, L) for LM loss, optional (Stage 3b co-training)

        Returns:
            loss: scalar tensor (compatible with HuggingFace Trainer)
        """
        # Routing metadata never changes tensor math.  With the opt-in strict
        # fast path, its CPU grid/count sidecar also reaches the VLM so Python
        # shape control does not synchronize CUDA scalars.
        supervision_mode_id = kwargs.pop("supervision_mode_id", None)
        action_loss_mask = kwargs.pop("action_loss_mask", None)
        action_context_mask = kwargs.pop("action_context_mask", None)
        if action_loss_mask is not None:
            cpu_metadata = self._strict_cpu_metadata(kwargs)
            kwargs["dof_mask"] = apply_action_loss_mask(
                kwargs.get("dof_mask"),
                action_loss_mask,
                validate=not bool(
                    cpu_metadata
                    and cpu_metadata.get("action_loss_mask_validated", False)
                ),
            )
        if self.head_type == "lingbot":
            return self._forward_lingbot(
                supervision_mode_id=supervision_mode_id,
                action_context_mask=action_context_mask,
                **kwargs,
            )
        elif self.head_type == "gr00t":
            self._reject_restricted_action_context(
                action_context_mask, kwargs.get("attention_mask")
            )
            return self._forward_gr00t(
                supervision_mode_id=supervision_mode_id, **kwargs
            )
        elif self.head_type == "vla_adapter":
            self._reject_restricted_action_context(
                action_context_mask, kwargs.get("attention_mask")
            )
            return self._forward_vla_adapter(
                supervision_mode_id=supervision_mode_id, **kwargs
            )
        else:
            raise ValueError(f"Unknown action_head_type: {self.head_type}")

    @staticmethod
    def _reject_restricted_action_context(
        action_context_mask: Tensor | None,
        vlm_attention_mask: Tensor | None,
    ) -> None:
        """Fail closed when a head cannot enforce answer-free action K/V."""

        if action_context_mask is None:
            return
        if vlm_attention_mask is None or action_context_mask.shape != vlm_attention_mask.shape:
            raise ValueError(
                "restricted action context requires a matching 2-D VLM "
                "attention mask"
            )
        if not torch.equal(
            action_context_mask.to(dtype=torch.bool),
            vlm_attention_mask.to(dtype=torch.bool),
        ):
            raise NotImplementedError(
                "inverse_dynamics_joint answer masking is implemented for the "
                "LingBot action head only"
            )

    def _forward_lingbot(self, **kwargs) -> dict:
        # Extract action-specific inputs
        robot_state = kwargs.pop("robot_state", None)
        actions = kwargs.pop("actions", None)
        dof_mask = kwargs.pop("dof_mask", None)
        labels = kwargs.pop("labels", None)  # pop early to avoid leaking into Qwen3VLModel
        dataset_id = kwargs.pop("dataset_id", None)  # (B,) int tensor for per-dataset logging
        supervision_mode_id = kwargs.pop("supervision_mode_id", None)
        action_context_mask = kwargs.pop("action_context_mask", None)
        compact_action_batch = bool(
            getattr(self, "_spavla_compact_action_batch", False)
        )
        raw_metadata = kwargs.get("spavla_cpu_metadata")
        cpu_metadata = self._strict_cpu_metadata(kwargs)
        if compact_action_batch and isinstance(raw_metadata, dict):
            # Compaction itself needs the validated host indices, so also use
            # that sidecar for routing predicates even when the broader strict
            # fast path is disabled.
            cpu_metadata = raw_metadata

        # Route to VLM-only forward when no real action data:
        # - robot_state/actions missing, OR
        # - dof_mask all zeros (e.g. mindcube batch padded with fake actions)
        has_real_actions = self._batch_has_real_actions(
            robot_state,
            actions,
            dof_mask,
            cpu_metadata,
        )
        if not has_real_actions:
            # Create dummy action inputs so we take the SAME forward path as the
            # action branch. This is critical for multi-GPU: ZeRO-2 backward hooks
            # must fire in the same order on all ranks, which requires identical
            # compute graph structure. Different code paths → different backward
            # traversal order → NCCL ALLREDUCE deadlock.
            B = kwargs["input_ids"].shape[0]
            device = kwargs["input_ids"].device
            dtype = next(self.parameters()).dtype
            robot_state = torch.zeros(B, self.action_config.max_state_dim, device=device, dtype=dtype)
            actions = torch.zeros(B, self.action_config.n_action_steps, self.action_config.max_action_dim, device=device, dtype=dtype)
            dof_mask = torch.zeros(B, self.action_config.max_action_dim, device=device, dtype=dtype)
            # dof_mask=0 → flow_loss will be zero (masked out), but the full
            # compute graph is built so backward hooks fire identically on all ranks.

        action_sample_indices = None
        action_sample_indices_cpu = None
        if compact_action_batch:
            if not isinstance(raw_metadata, dict):
                raise RuntimeError(
                    "compact_action_batch requires collator CPU metadata"
                )
            active_indices = tuple(
                int(index)
                for index in raw_metadata.get(
                    "valid_action_sample_indices", ()
                )
            )
            # Preserve one fully masked row on action-empty ranks so every rank
            # executes the same trainable modules and distributed hooks.
            if not active_indices:
                active_indices = (0,)
            action_sample_indices = torch.tensor(
                active_indices,
                device=kwargs["input_ids"].device,
                dtype=torch.long,
            )
            action_sample_indices_cpu = active_indices

        # Compute flow matching loss (reuses VLM hidden states for LM loss)
        vlm_inputs = kwargs  # remaining kwargs are VLM inputs
        flow_loss, vlm_out, per_sample_loss, per_dim_loss, per_horizon_loss = self.compute_flow_loss(
            vlm_inputs, robot_state, actions, dof_mask,
            use_ki=self.action_config.use_ki,
            action_context_mask=action_context_mask,
            action_sample_indices=action_sample_indices,
            action_sample_indices_cpu=action_sample_indices_cpu,
        )

        # Per-dataset loss logging
        per_dataset_losses = {}
        valid_action_samples = (
            dof_mask.sum(dim=-1) > 0
            if dof_mask is not None
            else torch.ones_like(per_sample_loss, dtype=torch.bool)
        )
        action_dataset_ids = self._metadata_id_set(
            cpu_metadata, "action_dataset_ids"
        )
        if dataset_id is not None and len(self.dataset_names) > 0:
            for ds_idx, ds_name in enumerate(self.dataset_names):
                mask = (dataset_id == ds_idx) & valid_action_samples
                include_dataset = (
                    ds_idx in action_dataset_ids
                    if action_dataset_ids is not None
                    else bool(mask.any())
                )
                if include_dataset:
                    per_dataset_losses[f"flow_loss/{ds_name}"] = per_sample_loss[mask].mean().detach()

        # Per-dim loss logging — only valid dims (where dof_mask >0 anywhere in batch)
        # Useful to confirm gripper / yaw / etc. are dragging up total flow_loss.
        if has_real_actions and dof_mask is not None:
            valid_action_dims = self._metadata_id_set(
                cpu_metadata, "valid_action_dims"
            )
            if valid_action_dims is None:
                valid_dim_mask = dof_mask.sum(dim=0) > 0
                valid_action_dims = {
                    d
                    for d in range(per_dim_loss.shape[0])
                    if bool(valid_dim_mask[d])
                }
            for d in sorted(valid_action_dims):
                per_dataset_losses[f"flow_loss_dim/{d}"] = per_dim_loss[d].detach()
            # Also log first / mid / last horizon to spot horizon-tail divergence
            T = per_horizon_loss.shape[0]
            if T >= 1:
                per_dataset_losses["flow_loss_horizon/t0"] = per_horizon_loss[0].detach()
            if T >= 3:
                per_dataset_losses["flow_loss_horizon/t_mid"] = per_horizon_loss[T // 2].detach()
                per_dataset_losses["flow_loss_horizon/t_last"] = per_horizon_loss[-1].detach()

        # LM loss for co-training (Stage 3b: vlm_trainable=True).  The run-level
        # lm_loss_weight is identical on all ranks.  A zero weight bypasses lm_head
        # completely; a positive weight computes it on all trainable-VLM ranks even
        # when that rank's labels are all ignored, preserving the distributed graph.
        # The helper uses sum + a clamped denominator so all-ignored labels yield 0.
        lm_weight = float(getattr(self.action_config, "lm_loss_weight", 1.0))
        vlm_trainable = any(p.requires_grad for p in self.vlm.parameters())
        lm_loss, lm_sample_sums, lm_sample_counts = compute_lm_loss_if_enabled(
            lm_head=self._vlm_inner.lm_head,
            hidden_states=vlm_out,
            labels=labels,
            lm_loss_weight=lm_weight,
            vlm_trainable=vlm_trainable,
            return_details=True,
        )

        # Route- and dataset-resolved diagnostics.  They are detached here and
        # globally aggregated by SpaVLATrainer at the logging boundary.
        mode_names = {
            0: "plain_action",
            1: "action_only",
            2: "legacy_joint",
            3: "reasoning_only",
            4: "reasoning_action",
            5: "inverse_dynamics_joint",
            6: "qa_then_action",
        }
        action_mode_ids = self._metadata_id_set(
            cpu_metadata, "action_supervision_mode_ids"
        )
        lm_mode_ids = self._metadata_id_set(
            cpu_metadata, "lm_supervision_mode_ids"
        )
        if supervision_mode_id is not None:
            for mode_id, mode_name in mode_names.items():
                route_mask = supervision_mode_id == mode_id
                flow_mask = route_mask & valid_action_samples
                include_flow_mode = (
                    mode_id in action_mode_ids
                    if action_mode_ids is not None
                    else bool(flow_mask.any())
                )
                if include_flow_mode:
                    per_dataset_losses[f"flow_loss_mode/{mode_name}"] = (
                        per_sample_loss[flow_mask].mean().detach()
                    )
                if lm_sample_counts is not None:
                    token_count = lm_sample_counts[route_mask].sum()
                    include_lm_mode = (
                        mode_id in lm_mode_ids
                        if lm_mode_ids is not None
                        else bool(token_count > 0)
                    )
                    if include_lm_mode:
                        per_dataset_losses[f"lm_loss_mode/{mode_name}"] = (
                            lm_sample_sums[route_mask].sum()
                            / token_count
                        ).detach()
        if (
            dataset_id is not None
            and lm_sample_counts is not None
            and len(self.dataset_names) > 0
        ):
            lm_dataset_ids = self._metadata_id_set(
                cpu_metadata, "lm_dataset_ids"
            )
            for ds_idx, ds_name in enumerate(self.dataset_names):
                dataset_mask = dataset_id == ds_idx
                token_count = lm_sample_counts[dataset_mask].sum()
                include_lm_dataset = (
                    ds_idx in lm_dataset_ids
                    if lm_dataset_ids is not None
                    else bool(token_count > 0)
                )
                if include_lm_dataset:
                    per_dataset_losses[f"lm_loss/{ds_name}"] = (
                        lm_sample_sums[dataset_mask].sum()
                        / token_count
                    ).detach()

        # Combine losses
        total_loss = flow_loss * self.action_config.flow_loss_weight
        if lm_loss is not None and lm_weight > 0:
            total_loss = total_loss + lm_loss * lm_weight

        result = {"loss": total_loss, "flow_loss": flow_loss.detach()}
        result["action_sample_fraction"] = (
            valid_action_samples.float().mean().detach()
        )
        if labels is not None:
            result["lm_supervised_sample_fraction"] = (
                (labels != -100).any(dim=-1).float().mean().detach()
            )
        if lm_loss is not None:
            result["lm_loss"] = lm_loss.detach()
        result.update(per_dataset_losses)
        return result

    # ──────────────────────────────────────────────────────────────
    # GR00T: Forward / Loss / Inference
    # ──────────────────────────────────────────────────────────────

    def _forward_gr00t(self, **kwargs) -> dict:
        """GR00T forward: VLM → last-layer hidden states → DiT cross-attention → flow matching."""
        robot_state = kwargs.pop("robot_state", None)
        actions = kwargs.pop("actions", None)
        dof_mask = kwargs.pop("dof_mask", None)
        labels = kwargs.pop("labels", None)
        dataset_id = kwargs.pop("dataset_id", None)
        kwargs.pop("supervision_mode_id", None)
        cpu_metadata = self._strict_cpu_metadata(kwargs)

        has_real_actions = self._batch_has_real_actions(
            robot_state,
            actions,
            dof_mask,
            cpu_metadata,
        )
        if not has_real_actions:
            B = kwargs["input_ids"].shape[0]
            device = kwargs["input_ids"].device
            dtype = next(self.parameters()).dtype
            robot_state = torch.zeros(B, self.action_config.max_state_dim, device=device, dtype=dtype)
            actions = torch.zeros(B, self.action_config.n_action_steps, self.action_config.max_action_dim, device=device, dtype=dtype)
            dof_mask = torch.zeros(B, self.action_config.max_action_dim, device=device, dtype=dtype)

        vlm_inputs = kwargs
        flow_loss, vlm_out, per_sample_loss, per_dim_loss, per_horizon_loss = self._compute_flow_loss_gr00t(
            vlm_inputs, robot_state, actions, dof_mask,
        )

        per_dataset_losses = {}
        valid_action_samples = (
            dof_mask.sum(dim=-1) > 0
            if dof_mask is not None
            else torch.ones_like(per_sample_loss, dtype=torch.bool)
        )
        action_dataset_ids = self._metadata_id_set(
            cpu_metadata, "action_dataset_ids"
        )
        if dataset_id is not None and len(self.dataset_names) > 0:
            for ds_idx, ds_name in enumerate(self.dataset_names):
                mask = (dataset_id == ds_idx) & valid_action_samples
                include_dataset = (
                    ds_idx in action_dataset_ids
                    if action_dataset_ids is not None
                    else bool(mask.any())
                )
                if include_dataset:
                    per_dataset_losses[f"flow_loss/{ds_name}"] = per_sample_loss[mask].mean().detach()

        if has_real_actions and dof_mask is not None:
            valid_action_dims = self._metadata_id_set(
                cpu_metadata, "valid_action_dims"
            )
            if valid_action_dims is None:
                valid_dim_mask = dof_mask.sum(dim=0) > 0
                valid_action_dims = {
                    d
                    for d in range(per_dim_loss.shape[0])
                    if bool(valid_dim_mask[d])
                }
            for d in sorted(valid_action_dims):
                per_dataset_losses[f"flow_loss_dim/{d}"] = per_dim_loss[d].detach()
            T = per_horizon_loss.shape[0]
            if T >= 1:
                per_dataset_losses["flow_loss_horizon/t0"] = per_horizon_loss[0].detach()
            if T >= 3:
                per_dataset_losses["flow_loss_horizon/t_mid"] = per_horizon_loss[T // 2].detach()
                per_dataset_losses["flow_loss_horizon/t_last"] = per_horizon_loss[-1].detach()

        # LM loss (co-training)
        lm_weight = float(getattr(self.action_config, "lm_loss_weight", 1.0))
        vlm_trainable = any(p.requires_grad for p in self.vlm.parameters())
        lm_loss = compute_lm_loss_if_enabled(
            lm_head=self._vlm_inner.lm_head,
            hidden_states=vlm_out,
            labels=labels,
            lm_loss_weight=lm_weight,
            vlm_trainable=vlm_trainable,
        )

        total_loss = flow_loss * self.action_config.flow_loss_weight
        if lm_loss is not None and lm_weight > 0:
            total_loss = total_loss + lm_loss * lm_weight

        result = {"loss": total_loss, "flow_loss": flow_loss.detach()}
        result["action_sample_fraction"] = (
            valid_action_samples.float().mean().detach()
        )
        if labels is not None:
            result["lm_supervised_sample_fraction"] = (
                (labels != -100).any(dim=-1).float().mean().detach()
            )
        if lm_loss is not None:
            result["lm_loss"] = lm_loss.detach()
        result.update(per_dataset_losses)
        return result

    def _compute_flow_loss_gr00t(self, vlm_inputs, robot_state, actions, dof_mask):
        """GR00T flow matching loss: VLM forward → DiT with cross-attention.
        Supports repeated_diffusion_steps: repeat batch R times with independent noise/t."""
        B = actions.shape[0]
        device = actions.device
        dtype = actions.dtype

        # VLM forward — get last-layer hidden states as context (done ONCE)
        vlm_hidden, position_embeddings, position_ids, causal_mask, deepstack_embeds, visual_pos_masks, \
            vggt_multi_layer_feat, vggt_images, vggt_grid_hw = self._prepare_vlm_embeddings(vlm_inputs)

        # Run VLM decoder to get final hidden states (context for cross-attention)
        vlm_context = self._run_vlm_decoder(vlm_hidden, position_embeddings, causal_mask,
                                            deepstack_embeds, visual_pos_masks)

        # Encode DINOv2+VGGT tokens
        vggt_n_image_frames = self._vggt_frame_counts_from_inputs(vlm_inputs)
        dino_tokens = self._encode_dino_tokens(
            vggt_multi_layer_feat,
            vggt_images,
            vggt_grid_hw,
            vggt_n_image_frames,
            expected_batch_size=B,
        )

        # Repeated diffusion: repeat everything R times, sample independent noise/t
        R = self.action_config.repeated_diffusion_steps
        vlm_context_orig = vlm_context  # keep original for LM loss (not repeated)
        if R > 1:
            actions = actions.repeat(R, 1, 1)
            robot_state = robot_state.repeat(R, 1)
            if dof_mask is not None:
                dof_mask = dof_mask.repeat(R, 1)
            vlm_context = vlm_context.repeat(R, 1, 1)
            if dino_tokens is not None:
                dino_tokens = dino_tokens.repeat(R, 1, 1)
            B = B * R

        # Sample time (independent per repeated sample)
        t = sample_beta(self.action_config.time_alpha, self.action_config.time_beta, B, device).to(dtype)
        t = t * 0.999 + 0.001

        # Interpolation
        noise = torch.randn_like(actions)
        t_expanded = t[:, None, None]
        x_t = t_expanded * noise + (1 - t_expanded) * actions
        u_t = noise - actions

        # Prepare DiT input sequence: [future_tokens, state, action_tokens]
        H = self.action_config.hidden_size
        state_emb = self.state_proj(robot_state).unsqueeze(1)  # (B, 1, H)
        action_emb = self.action_in_proj(x_t)  # (B, T, H)

        # Time conditioning
        time_sinusoidal = create_sinusoidal_pos_embedding(t, self.action_config.time_embed_dim)
        timestep_cond = self.time_embed_mlp(time_sinusoidal)  # (B, H)

        # Build sequence
        parts = []
        if self.future_tokens is not None:
            future_tok = self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)  # (B, N_f, H)
            parts.append(future_tok)
        parts.append(state_emb)
        if dino_tokens is not None:
            if dino_tokens.shape[0] == 1:
                dino_tokens = dino_tokens.expand(B, -1, -1)
            parts.append(dino_tokens)
        parts.append(action_emb)
        dit_input = torch.cat(parts, dim=1)  # (B, N_f+1+[N_dino]+T, H)

        # DiT forward with interleaved cross/self-attention
        h = dit_input
        for idx, block in enumerate(self.dit_blocks):
            if self.action_config.interleave_self_attention and idx % 2 == 1:
                # Self-attention layer: context = h itself
                h = block(h, timestep_cond, h)
            else:
                # Cross-attention layer: context = VLM hidden states
                h = block(h, timestep_cond, vlm_context)
        h = self.action_final_norm(h)

        # Extract action predictions (skip future_tokens + state + dino)
        n_prefix = self.action_config.num_future_tokens + 1
        if dino_tokens is not None:
            n_prefix += dino_tokens.shape[1]
        action_pred_hidden = h[:, n_prefix:, :]
        v_t = self.action_out_proj(action_pred_hidden)

        # MSE loss with dof_mask
        loss_raw = F.mse_loss(v_t, u_t, reduction="none")
        loss, per_sample, per_dim_loss, per_horizon_loss = (
            reduce_flow_matching_loss(loss_raw, dof_mask)
        )

        # If repeated diffusion, average per_sample back to original batch size
        R = self.action_config.repeated_diffusion_steps
        if R > 1:
            per_sample = per_sample.view(R, -1).mean(dim=0)  # (B_orig,)

        return loss, vlm_context_orig, per_sample, per_dim_loss, per_horizon_loss

    def _run_vlm_decoder(self, vlm_hidden_states, position_embeddings, attention_mask,
                         deepstack_visual_embeds, visual_pos_masks):
        """Run full VLM decoder and return final hidden states (for GR00T cross-attention)."""
        vlm_layers = self._vlm_inner.model.language_model.layers
        for layer_idx, vlm_layer in enumerate(vlm_layers):
            vlm_hidden_states = vlm_layer(
                vlm_hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
            )
            if deepstack_visual_embeds is not None and layer_idx < len(deepstack_visual_embeds):
                vlm_hidden_states = self._deepstack_process(
                    vlm_hidden_states, visual_pos_masks,
                    deepstack_visual_embeds[layer_idx],
                )
        vlm_hidden_states = self._vlm_inner.model.language_model.norm(vlm_hidden_states)
        return vlm_hidden_states

    @torch.no_grad()
    def _sample_actions_gr00t(self, vlm_inputs, robot_state, n_steps=None):
        """GR00T inference: Euler ODE with cached VLM context."""
        n_steps = n_steps or self.action_config.num_inference_steps
        B = robot_state.shape[0]
        device = robot_state.device
        dtype = robot_state.dtype

        # VLM forward once
        vlm_hidden, position_embeddings, position_ids, causal_mask, deepstack_embeds, visual_pos_masks, \
            vggt_multi_layer_feat, vggt_images, vggt_grid_hw = self._prepare_vlm_embeddings(vlm_inputs)
        vlm_context = self._run_vlm_decoder(vlm_hidden, position_embeddings, causal_mask,
                                            deepstack_embeds, visual_pos_masks)

        # Encode DINOv2+VGGT tokens once
        vggt_n_image_frames = self._vggt_frame_counts_from_inputs(vlm_inputs)
        dino_tokens = self._encode_dino_tokens(
            vggt_multi_layer_feat,
            vggt_images,
            vggt_grid_hw,
            vggt_n_image_frames,
            expected_batch_size=B,
        )
        if dino_tokens is not None and dino_tokens.shape[0] == 1:
            dino_tokens = dino_tokens.expand(B, -1, -1)

        # Start from noise
        x_t = torch.randn(B, self.action_config.n_action_steps, self.action_config.max_action_dim,
                           device=device, dtype=dtype)

        dt = -1.0 / n_steps
        t_scalar = 1.0
        H = self.action_config.hidden_size

        n_prefix = self.action_config.num_future_tokens + 1
        if dino_tokens is not None:
            n_prefix += dino_tokens.shape[1]

        for step in range(n_steps):
            t = torch.full((B,), t_scalar, device=device, dtype=dtype)
            state_emb = self.state_proj(robot_state).unsqueeze(1)
            action_emb = self.action_in_proj(x_t)
            time_sinusoidal = create_sinusoidal_pos_embedding(t, self.action_config.time_embed_dim)
            timestep_cond = self.time_embed_mlp(time_sinusoidal)

            parts = []
            if self.future_tokens is not None:
                future_tok = self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)
                parts.append(future_tok)
            parts.append(state_emb)
            if dino_tokens is not None:
                parts.append(dino_tokens)
            parts.append(action_emb)
            dit_input = torch.cat(parts, dim=1)

            h = dit_input
            for block in self.dit_blocks:
                h = block(h, timestep_cond, vlm_context)
            h = self.action_final_norm(h)

            v_t = self.action_out_proj(h[:, n_prefix:, :])
            x_t = x_t + dt * v_t
            t_scalar += dt

        return x_t

    # ──────────────────────────────────────────────────────────────
    # VLA-Adapter: Forward / Loss / Inference
    # ──────────────────────────────────────────────────────────────

    def _forward_vla_adapter(self, **kwargs) -> dict:
        """VLA-Adapter forward with dual-branch co-training.

        LM branch: VLM LoRA enabled → lm_loss updates LoRA.
        Action branch: VLM LoRA frozen → action_loss updates queries + action_head only.
        """
        robot_state = kwargs.pop("robot_state", None)
        actions = kwargs.pop("actions", None)
        dof_mask = kwargs.pop("dof_mask", None)
        labels = kwargs.pop("labels", None)
        dataset_id = kwargs.pop("dataset_id", None)
        kwargs.pop("supervision_mode_id", None)
        cpu_metadata = self._strict_cpu_metadata(kwargs)

        has_real_actions = self._batch_has_real_actions(
            robot_state,
            actions,
            dof_mask,
            cpu_metadata,
        )
        if not has_real_actions:
            B = kwargs["input_ids"].shape[0]
            device = kwargs["input_ids"].device
            dtype = next(self.parameters()).dtype
            robot_state = torch.zeros(B, self.action_config.max_state_dim, device=device, dtype=dtype)
            actions = torch.zeros(B, self.action_config.n_action_steps, self.action_config.max_action_dim, device=device, dtype=dtype)
            dof_mask = torch.zeros(B, self.action_config.max_action_dim, device=device, dtype=dtype)

        vlm_inputs = kwargs

        # ── Action branch (gradient-isolated inside _compute_loss_vla_adapter) ──
        flow_loss, vlm_out, per_sample_loss, per_dim_loss, per_horizon_loss = self._compute_loss_vla_adapter(
            vlm_inputs, robot_state, actions, dof_mask,
        )

        # ── LM branch: separate VLM forward with LoRA enabled ──
        lm_weight = float(getattr(self.action_config, "lm_loss_weight", 1.0))
        vlm_trainable = any(p.requires_grad for p in self.vlm.parameters())
        if labels is not None and vlm_trainable and lm_weight > 0:
            # LM forward uses normal VLM (LoRA enabled)
            # Use a shallow copy of vlm_inputs to avoid dict mutation issues
            vlm_inputs_lm = dict(vlm_inputs)
            vlm_hidden_lm, pos_emb_lm, pos_ids_lm, mask_lm, ds_emb_lm, vis_mask_lm, \
                _, _, _ = self._prepare_vlm_embeddings(vlm_inputs_lm)
            vlm_out_lm = self._run_vlm_decoder(vlm_hidden_lm, pos_emb_lm, mask_lm, ds_emb_lm, vis_mask_lm)

            lm_loss = compute_lm_loss_if_enabled(
                lm_head=self._vlm_inner.lm_head,
                hidden_states=vlm_out_lm,
                labels=labels,
                lm_loss_weight=lm_weight,
                vlm_trainable=vlm_trainable,
            )
        else:
            lm_loss = compute_lm_loss_if_enabled(
                lm_head=self._vlm_inner.lm_head,
                hidden_states=vlm_out,
                labels=labels,
                lm_loss_weight=lm_weight,
                vlm_trainable=vlm_trainable,
            )

        # ── Combine losses ──
        per_dataset_losses = {}
        valid_action_samples = (
            dof_mask.sum(dim=-1) > 0
            if dof_mask is not None
            else torch.ones_like(per_sample_loss, dtype=torch.bool)
        )
        action_dataset_ids = self._metadata_id_set(
            cpu_metadata, "action_dataset_ids"
        )
        if dataset_id is not None and len(self.dataset_names) > 0:
            for ds_idx, ds_name in enumerate(self.dataset_names):
                mask = (dataset_id == ds_idx) & valid_action_samples
                include_dataset = (
                    ds_idx in action_dataset_ids
                    if action_dataset_ids is not None
                    else bool(mask.any())
                )
                if include_dataset:
                    per_dataset_losses[f"flow_loss/{ds_name}"] = per_sample_loss[mask].mean().detach()

        if has_real_actions and dof_mask is not None:
            valid_action_dims = self._metadata_id_set(
                cpu_metadata, "valid_action_dims"
            )
            if valid_action_dims is None:
                valid_dim_mask = dof_mask.sum(dim=0) > 0
                valid_action_dims = {
                    d
                    for d in range(per_dim_loss.shape[0])
                    if bool(valid_dim_mask[d])
                }
            for d in sorted(valid_action_dims):
                per_dataset_losses[f"flow_loss_dim/{d}"] = per_dim_loss[d].detach()
            T = per_horizon_loss.shape[0]
            if T >= 1:
                per_dataset_losses["flow_loss_horizon/t0"] = per_horizon_loss[0].detach()
            if T >= 3:
                per_dataset_losses["flow_loss_horizon/t_mid"] = per_horizon_loss[T // 2].detach()
                per_dataset_losses["flow_loss_horizon/t_last"] = per_horizon_loss[-1].detach()

        total_loss = flow_loss * self.action_config.flow_loss_weight
        if lm_loss is not None and lm_weight > 0:
            total_loss = total_loss + lm_loss * lm_weight

        result = {"loss": total_loss, "flow_loss": flow_loss.detach()}
        result["action_sample_fraction"] = (
            valid_action_samples.float().mean().detach()
        )
        if labels is not None:
            result["lm_supervised_sample_fraction"] = (
                (labels != -100).any(dim=-1).float().mean().detach()
            )
        if lm_loss is not None:
            result["lm_loss"] = lm_loss.detach()
        result.update(per_dataset_losses)
        return result

    def _compute_loss_vla_adapter(self, vlm_inputs, robot_state, actions, dof_mask):
        """VLA-Adapter flow matching loss with dual forward for co-training.

        Action branch: VLM LoRA frozen, queries through VLM, per-layer query KV injection.
        Action head: action Q attend to [query KV + action KV (self)].

        Gradient isolation: detach per-layer query hidden states from VLM computation graph,
        but retain gradient path to action_queries via a separate residual connection.
        This ensures action_loss updates action_queries but NOT VLM/LoRA params.
        """
        B = actions.shape[0]
        device = actions.device
        dtype = actions.dtype
        config = self.action_config

        # ── Sample time and interpolate ──
        t = sample_beta(config.time_alpha, config.time_beta, B, device).to(dtype)
        t = t * 0.999 + 0.001
        noise = torch.randn_like(actions)
        t_expanded = t[:, None, None]
        x_t = t_expanded * noise + (1 - t_expanded) * actions
        u_t = noise - actions

        # ── Action branch: queries through VLM ──
        vlm_hidden, position_embeddings, position_ids, causal_mask, deepstack_embeds, visual_pos_masks, \
            vggt_multi_layer_feat, vggt_images, vggt_grid_hw = self._prepare_vlm_embeddings(vlm_inputs)

        # Append queries + proprio to VLM sequence
        query_embeds = self.action_queries.weight.unsqueeze(0).expand(B, -1, -1)  # (B, N_q, vlm_H)
        state_emb_vlm = self.state_proj(robot_state).unsqueeze(1)  # (B, 1, vlm_H)
        query_with_state = torch.cat([query_embeds, state_emb_vlm], dim=1)  # (B, N_q+1, vlm_H)

        vlm_with_queries = torch.cat([vlm_hidden, query_with_state], dim=1)

        num_vlm_tokens = vlm_hidden.shape[1]
        query_total_len = config.num_action_queries + 1
        query_position_ids = _build_action_position_ids(position_ids, query_total_len)
        rotary_emb = self._vlm_inner.model.language_model.rotary_emb
        query_cos, query_sin = rotary_emb(query_with_state, query_position_ids)
        vlm_cos, vlm_sin = position_embeddings
        full_cos = torch.cat([vlm_cos, query_cos], dim=1)
        full_sin = torch.cat([vlm_sin, query_sin], dim=1)

        # Run VLM decoder, collect per-layer query hidden states
        vlm_layers = self._vlm_inner.model.language_model.layers
        h = vlm_with_queries
        per_layer_query_hidden = []

        for layer_idx, vlm_layer in enumerate(vlm_layers):
            # Use attention_mask=None for causal attention (flash_attention_2 default).
            # The original causal_mask is sized for VLM-only sequence and won't fit extended sequence.
            h = vlm_layer(h, position_embeddings=(full_cos, full_sin), attention_mask=None)
            if deepstack_embeds is not None and layer_idx < len(deepstack_embeds):
                h_vlm = h[:, :num_vlm_tokens, :]
                h_vlm = self._deepstack_process(h_vlm, visual_pos_masks, deepstack_embeds[layer_idx])
                h = torch.cat([h_vlm, h[:, num_vlm_tokens:, :]], dim=1)
            # Detach query hidden from VLM computation graph to prevent action_loss → VLM/LoRA.
            # Gradient to action_queries is maintained via the residual: query_embeds is a leaf
            # that enters the VLM at layer 0; detaching per-layer outputs cuts the VLM path
            # but we add back the original query_with_state (which has grad) below.
            per_layer_query_hidden.append(h[:, num_vlm_tokens:, :].detach())

        h = self._vlm_inner.model.language_model.norm(h)
        vlm_out = h[:, :num_vlm_tokens, :].detach()  # LM loss uses separate forward

        # Add back gradient path to action_queries:
        # per_layer_query_hidden[i] is detached VLM output. We add the original query_with_state
        # (which retains grad to action_queries) as a residual, so action_loss can update queries.
        per_layer_query_hidden_with_grad = [
            qh + query_with_state - query_with_state.detach()  # identity in value, but grad flows to query_with_state
            for qh in per_layer_query_hidden
        ]

        # ── Prepare action tokens ──
        action_emb = self.action_in_proj(x_t)  # (B, T, H)
        time_sinusoidal = create_sinusoidal_pos_embedding(t, config.time_embed_dim)
        timestep_cond = self.time_embed_mlp(time_sinusoidal)  # (B, H)

        T_act = action_emb.shape[1]
        time_broadcast = timestep_cond.unsqueeze(1).expand(-1, T_act, -1)
        action_time = torch.cat([action_emb, time_broadcast], dim=-1)
        action_emb_fused = F.silu(self.action_time_mlp_in(action_time))
        action_emb_fused = self.action_time_mlp_out(action_emb_fused)

        # ── Encode DINOv2+VGGT scene tokens ──
        vggt_n_image_frames = self._vggt_frame_counts_from_inputs(vlm_inputs)
        dino_tokens = self._encode_dino_tokens(
            vggt_multi_layer_feat,
            vggt_images,
            vggt_grid_hw,
            vggt_n_image_frames,
            expected_batch_size=B,
        )
        if dino_tokens is not None and dino_tokens.shape[0] == 1:
            dino_tokens = dino_tokens.expand(B, -1, -1)

        # Build action sequence: [scene_tokens, action_tokens]
        if dino_tokens is not None:
            action_hidden = torch.cat([dino_tokens, action_emb_fused], dim=1)  # (B, N_scene+T, H)
        else:
            action_hidden = action_emb_fused  # (B, T, H)

        # ── Per-layer two-stream attention ──
        vlm_layers = self._vlm_inner.model.language_model.layers
        L_action_seq = action_hidden.shape[1]  # N_scene + T (or just T if no dino)
        for layer_idx, action_layer in enumerate(self.action_expert_layers):
            # Query KV: use VLM's own k_proj/v_proj (same as lingbot extracts VLM KV)
            qh = per_layer_query_hidden_with_grad[layer_idx]  # (B, N_q+1, vlm_H)
            vlm_attn = vlm_layers[layer_idx].self_attn
            hidden_shape_kv = (B, query_total_len, -1, config.head_dim)
            query_k = vlm_attn.k_norm(vlm_attn.k_proj(qh).view(hidden_shape_kv))
            query_v = vlm_attn.v_proj(qh).view(hidden_shape_kv)

            # Action QKV (includes scene tokens if present)
            act_q, act_k, act_v, act_gate = action_layer.compute_qkv(action_hidden, timestep_cond)

            # Concat query KV + action KV
            full_k = torch.cat([query_k, act_k], dim=1)
            full_v = torch.cat([query_v, act_v], dim=1)

            # Multi-head attention
            act_num_kv_groups = action_layer.num_heads // action_layer.num_kv_heads
            act_q_attn = act_q.transpose(1, 2)
            full_k_attn = full_k.transpose(1, 2)
            full_v_attn = full_v.transpose(1, 2)
            full_k_attn = _repeat_kv(full_k_attn, act_num_kv_groups)
            full_v_attn = _repeat_kv(full_v_attn, act_num_kv_groups)

            act_attn_out = F.scaled_dot_product_attention(
                act_q_attn, full_k_attn, full_v_attn,
                attn_mask=None, is_causal=False, dropout_p=0.0,
            )

            act_attn_out = act_attn_out.transpose(1, 2).reshape(B, L_action_seq, -1).contiguous()
            action_hidden = action_layer.post_attn(action_hidden, act_attn_out, act_gate, timestep_cond)

        action_hidden = self.action_final_norm(action_hidden)

        # ── Velocity prediction (skip scene tokens, only action positions) ──
        n_scene_prefix = dino_tokens.shape[1] if dino_tokens is not None else 0
        v_t = self.action_out_proj(action_hidden[:, n_scene_prefix:, :])

        # ── Flow matching MSE loss ──
        loss_raw = F.mse_loss(v_t, u_t, reduction="none")
        loss, per_sample, per_dim_loss, per_horizon_loss = (
            reduce_flow_matching_loss(loss_raw, dof_mask)
        )

        return loss, vlm_out, per_sample, per_dim_loss, per_horizon_loss

    @torch.no_grad()
    def _sample_actions_vla_adapter(self, vlm_inputs, robot_state):
        """VLA-Adapter inference: Euler ODE with cached per-layer query KV."""
        n_steps = self.action_config.num_inference_steps
        B = robot_state.shape[0]
        device = robot_state.device
        dtype = robot_state.dtype
        config = self.action_config

        # ── VLM forward with queries (once) ──
        vlm_hidden, position_embeddings, position_ids, causal_mask, deepstack_embeds, visual_pos_masks, \
            vggt_multi_layer_feat, vggt_images, vggt_grid_hw = self._prepare_vlm_embeddings(vlm_inputs)

        query_embeds = self.action_queries.weight.unsqueeze(0).expand(B, -1, -1)
        state_emb_vlm = self.state_proj(robot_state).unsqueeze(1)
        query_with_state = torch.cat([query_embeds, state_emb_vlm], dim=1)

        vlm_with_queries = torch.cat([vlm_hidden, query_with_state], dim=1)

        num_vlm_tokens = vlm_hidden.shape[1]
        query_total_len = config.num_action_queries + 1
        query_position_ids = _build_action_position_ids(position_ids, query_total_len)
        rotary_emb = self._vlm_inner.model.language_model.rotary_emb
        query_cos, query_sin = rotary_emb(query_with_state, query_position_ids)
        vlm_cos, vlm_sin = position_embeddings
        full_cos = torch.cat([vlm_cos, query_cos], dim=1)
        full_sin = torch.cat([vlm_sin, query_sin], dim=1)

        vlm_layers = self._vlm_inner.model.language_model.layers
        h = vlm_with_queries
        per_layer_query_hidden = []

        for layer_idx, vlm_layer in enumerate(vlm_layers):
            h = vlm_layer(h, position_embeddings=(full_cos, full_sin), attention_mask=None)
            if deepstack_embeds is not None and layer_idx < len(deepstack_embeds):
                h_vlm = h[:, :num_vlm_tokens, :]
                h_vlm = self._deepstack_process(h_vlm, visual_pos_masks, deepstack_embeds[layer_idx])
                h = torch.cat([h_vlm, h[:, num_vlm_tokens:, :]], dim=1)
            per_layer_query_hidden.append(h[:, num_vlm_tokens:, :])

        # Pre-compute per-layer query KV using VLM's k_proj/v_proj (cached for ODE loop)
        vlm_layers = self._vlm_inner.model.language_model.layers
        cached_query_kv = []
        for layer_idx, qh in enumerate(per_layer_query_hidden):
            vlm_attn = vlm_layers[layer_idx].self_attn
            hidden_shape_kv = (B, query_total_len, -1, config.head_dim)
            qk = vlm_attn.k_norm(vlm_attn.k_proj(qh).view(hidden_shape_kv))
            qv = vlm_attn.v_proj(qh).view(hidden_shape_kv)
            cached_query_kv.append((qk, qv))

        # ── Encode DINOv2+VGGT scene tokens (once, reused across ODE steps) ──
        vggt_n_image_frames = self._vggt_frame_counts_from_inputs(vlm_inputs)
        dino_tokens = self._encode_dino_tokens(
            vggt_multi_layer_feat,
            vggt_images,
            vggt_grid_hw,
            vggt_n_image_frames,
            expected_batch_size=B,
        )
        if dino_tokens is not None and dino_tokens.shape[0] == 1:
            dino_tokens = dino_tokens.expand(B, -1, -1)
        n_scene_prefix = dino_tokens.shape[1] if dino_tokens is not None else 0

        # ── ODE loop ──
        x_t = torch.randn(B, config.n_action_steps, config.max_action_dim, device=device, dtype=dtype)
        dt = -1.0 / n_steps
        t_scalar = 1.0

        for step in range(n_steps):
            t = torch.full((B,), t_scalar, device=device, dtype=dtype)
            action_emb = self.action_in_proj(x_t)
            time_sinusoidal = create_sinusoidal_pos_embedding(t, config.time_embed_dim)
            timestep_cond = self.time_embed_mlp(time_sinusoidal)

            T_act = action_emb.shape[1]
            time_broadcast = timestep_cond.unsqueeze(1).expand(-1, T_act, -1)
            action_time = torch.cat([action_emb, time_broadcast], dim=-1)
            action_emb_fused = F.silu(self.action_time_mlp_in(action_time))
            action_emb_fused = self.action_time_mlp_out(action_emb_fused)

            # Build sequence: [scene_tokens, action_tokens]
            if dino_tokens is not None:
                action_hidden = torch.cat([dino_tokens, action_emb_fused], dim=1)
            else:
                action_hidden = action_emb_fused

            L_action_seq = action_hidden.shape[1]
            for layer_idx, action_layer in enumerate(self.action_expert_layers):
                query_k, query_v = cached_query_kv[layer_idx]

                act_q, act_k, act_v, act_gate = action_layer.compute_qkv(action_hidden, timestep_cond)

                full_k = torch.cat([query_k, act_k], dim=1)
                full_v = torch.cat([query_v, act_v], dim=1)

                act_num_kv_groups = action_layer.num_heads // action_layer.num_kv_heads
                act_q_attn = act_q.transpose(1, 2)
                full_k_attn = full_k.transpose(1, 2)
                full_v_attn = full_v.transpose(1, 2)
                full_k_attn = _repeat_kv(full_k_attn, act_num_kv_groups)
                full_v_attn = _repeat_kv(full_v_attn, act_num_kv_groups)

                act_attn_out = F.scaled_dot_product_attention(
                    act_q_attn, full_k_attn, full_v_attn,
                    attn_mask=None, is_causal=False, dropout_p=0.0,
                )

                act_attn_out = act_attn_out.transpose(1, 2).reshape(B, L_action_seq, -1).contiguous()
                action_hidden = action_layer.post_attn(action_hidden, act_attn_out, act_gate, timestep_cond)

            action_hidden = self.action_final_norm(action_hidden)
            v_t = self.action_out_proj(action_hidden[:, n_scene_prefix:, :])
            x_t = x_t + dt * v_t
            t_scalar += dt

        return x_t

def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(q, k, cos, sin):
    """Apply rotary position embeddings (same as VLM's apply_rotary_pos_emb)."""
    cos = cos.unsqueeze(1)  # (B, 1, L, D)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _repeat_kv(hidden_states: Tensor, n_rep: int) -> Tensor:
    """Repeat KV heads for GQA. (B, H_kv, L, D) → (B, H_q, L, D)"""
    if n_rep == 1:
        return hidden_states
    B, H_kv, L, D = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(B, H_kv, n_rep, L, D)
    return hidden_states.reshape(B, H_kv * n_rep, L, D)
