import json
import math
from pathlib import Path
from contextvars import ContextVar
from types import MethodType
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Sequence


_VGGT_ROPE_MAX_POSITION: ContextVar[Optional[int]] = ContextVar(
    "spavla_vggt_rope_max_position",
    default=None,
)


def _sync_free_vggt_rope_forward(
    rope: nn.Module,
    tokens: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """VGGT's original 2-D RoPE with a host-derived cache bound.

    When no bound is active this delegates to the untouched external VGGT
    implementation. The strict fast path changes only how ``max_position`` is
    obtained; frequency construction, cache keys and rotary math are identical.
    """

    max_position = _VGGT_ROPE_MAX_POSITION.get()
    if max_position is None:
        return rope._spavla_legacy_forward(tokens, positions)

    assert tokens.size(-1) % 2 == 0, "Feature dimension must be even"
    assert positions.ndim == 3 and positions.shape[-1] == 2, (
        "Positions must have shape (batch_size, n_tokens, 2)"
    )
    feature_dim = tokens.size(-1) // 2
    cos_comp, sin_comp = rope._compute_frequency_components(
        feature_dim,
        int(max_position),
        tokens.device,
        tokens.dtype,
    )
    vertical_features, horizontal_features = tokens.chunk(2, dim=-1)
    vertical_features = rope._apply_1d_rope(
        vertical_features,
        positions[..., 0],
        cos_comp,
        sin_comp,
    )
    horizontal_features = rope._apply_1d_rope(
        horizontal_features,
        positions[..., 1],
        cos_comp,
        sin_comp,
    )
    return torch.cat((vertical_features, horizontal_features), dim=-1)


def install_sync_free_vggt_rope(rope: Optional[nn.Module]) -> bool:
    """Install an opt-in wrapper on the shared VGGT RoPE instance."""

    if rope is None:
        return False
    if hasattr(rope, "_spavla_legacy_forward"):
        return True
    required = ("_compute_frequency_components", "_apply_1d_rope", "forward")
    if any(not hasattr(rope, name) for name in required):
        raise TypeError("VGGT RoPE implementation is incompatible with SpaVLA")
    rope._spavla_legacy_forward = rope.forward
    rope.forward = MethodType(_sync_free_vggt_rope_forward, rope)
    return True


def derive_vggt_rope_max_position(
    height: int,
    width: int,
    patch_size,
    patch_start_idx: int,
) -> int:
    """Derive the exact legacy ``positions.max() + 1`` from image shape."""

    if isinstance(patch_size, Sequence):
        patch_h, patch_w = int(patch_size[0]), int(patch_size[1])
    else:
        patch_h = patch_w = int(patch_size)
    if patch_h <= 0 or patch_w <= 0:
        raise ValueError("VGGT patch size must be positive")
    grid_h = int(height) // patch_h
    grid_w = int(width) // patch_w
    special_offset = 1 if int(patch_start_idx) > 0 else 0
    return max(grid_h, grid_w) + special_offset


VIT_LORA_TARGET_SCOPES = ("attention", "all_linear")


class LoRALinear(nn.Module):
    """Lightweight LoRA wrapper for nn.Linear. Freezes original weight,
    adds trainable low-rank A/B matrices.
    output = original(x) + (x @ A^T @ B^T) * (alpha / r)
    """

    def __init__(self, original: nn.Linear, r: int = 16, alpha: int = 32):
        super().__init__()
        self.original = original
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        in_features = original.in_features
        out_features = original.out_features

        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B is zero-init → LoRA output starts at 0

        # Freeze original
        for p in self.original.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.original(x)
        lora_A = self.lora_A.to(x.dtype)
        lora_B = self.lora_B.to(x.dtype)
        lora = F.linear(F.linear(x, lora_A), lora_B) * self.scaling
        return base + lora


def inject_vit_lora(
    visual: nn.Module,
    num_layers: int = 6,
    r: int = 16,
    alpha: int = 32,
    target_scope: str = "attention",
) -> dict[str, int | str]:
    """Inject zero-output LoRA adapters into selected QwenViT blocks.

    ``attention`` preserves the historical SpaVLA behavior (``qkv`` and
    ``proj`` only). ``all_linear`` additionally adapts the two MLP linears and
    deliberately does *not* touch the native/deepstack mergers or any VGGT
    connector. Repeated calls are idempotent so a manifest-driven checkpoint
    loader can create the structure before ``load_state_dict`` and ``set_model``
    can safely enforce trainability afterwards.
    """
    if target_scope not in VIT_LORA_TARGET_SCOPES:
        raise ValueError(
            f"Unsupported ViT LoRA target_scope={target_scope!r}; "
            f"expected one of {VIT_LORA_TARGET_SCOPES}"
        )
    if r <= 0 or alpha <= 0:
        raise ValueError(f"ViT LoRA r/alpha must be positive, got r={r}, alpha={alpha}")

    blocks = visual.blocks
    total = len(blocks)
    if num_layers < 1 or num_layers > total:
        raise ValueError(
            f"vit_lora_layers must be in [1, {total}], got {num_layers}"
        )
    start = total - num_layers

    wrapped = 0
    existing = 0
    adapter_parameters = 0

    def _wrap(parent: nn.Module, name: str, qualified_name: str) -> None:
        nonlocal wrapped, existing, adapter_parameters
        module = getattr(parent, name)
        if isinstance(module, LoRALinear):
            if module.r != r or module.alpha != alpha:
                raise ValueError(
                    f"Existing ViT LoRA at {qualified_name} has "
                    f"r={module.r}, alpha={module.alpha}; requested r={r}, alpha={alpha}"
                )
            existing += 1
            adapter_parameters += module.lora_A.numel() + module.lora_B.numel()
            return
        if not isinstance(module, nn.Linear):
            raise TypeError(
                f"Expected nn.Linear at {qualified_name}, got {type(module).__name__}"
            )
        replacement = LoRALinear(module, r=r, alpha=alpha)
        setattr(parent, name, replacement)
        wrapped += 1
        adapter_parameters += replacement.lora_A.numel() + replacement.lora_B.numel()

    # LoRA-B is zero, so adding an adapter must preserve both the inherited
    # function *and* the subsequent flow-matching noise stream. Save/restore
    # RNG around all A initializations; doing it once (rather than per module)
    # keeps the 96 A matrices distinct while making injection RNG-transparent.
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    )
    try:
        for i in range(start, total):
            blk = blocks[i]
            _wrap(blk.attn, "qkv", f"blocks.{i}.attn.qkv")
            _wrap(blk.attn, "proj", f"blocks.{i}.attn.proj")
            if target_scope == "all_linear":
                _wrap(blk.mlp, "linear_fc1", f"blocks.{i}.mlp.linear_fc1")
                _wrap(blk.mlp, "linear_fc2", f"blocks.{i}.mlp.linear_fc2")
    finally:
        torch.random.set_rng_state(cpu_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)

    return {
        "total_layers": total,
        "selected_layers": num_layers,
        "target_scope": target_scope,
        "wrapped_modules": wrapped,
        "existing_modules": existing,
        "adapter_parameters": adapter_parameters,
    }


def merge_vit_lora(
    visual: nn.Module,
    *,
    safe_merge: bool = True,
) -> dict[str, int]:
    """Merge every custom QwenViT LoRA adapter into its native Linear.

    The adapters created by :func:`inject_vit_lora` live only below
    ``visual.blocks``.  Merging is deliberately restricted to that subtree so
    native/deepstack mergers and VGGT fusion modules can never be rewritten by
    this checkpoint-conversion path.
    """

    merged_modules = 0
    merged_parameters = 0
    adapter_parameters = 0

    def _merge_children(parent: nn.Module) -> None:
        nonlocal merged_modules, merged_parameters, adapter_parameters
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, LoRALinear):
                _merge_children(child)
                continue

            original = child.original
            with torch.no_grad():
                lora_a = child.lora_A.float()
                lora_b = child.lora_B.float()
                if safe_merge and (
                    not torch.isfinite(lora_a).all()
                    or not torch.isfinite(lora_b).all()
                ):
                    raise ValueError(
                        "Cannot merge non-finite QwenViT LoRA parameters"
                    )
                delta = torch.matmul(lora_b, lora_a).mul_(child.scaling)
                merged_weight = original.weight.float().add(delta)
                if safe_merge and not torch.isfinite(merged_weight).all():
                    raise ValueError(
                        "QwenViT LoRA merge produced a non-finite weight"
                    )
                original.weight.copy_(
                    merged_weight.to(dtype=original.weight.dtype)
                )

            setattr(parent, child_name, original)
            merged_modules += 1
            merged_parameters += original.weight.numel()
            adapter_parameters += child.lora_A.numel() + child.lora_B.numel()

    _merge_children(visual.blocks)
    remaining = [
        name
        for name, module in visual.blocks.named_modules()
        if isinstance(module, LoRALinear)
    ]
    if remaining:
        raise RuntimeError(
            "QwenViT LoRA merge left adapter modules behind: "
            f"{remaining[:8]}"
        )
    return {
        "merged_modules": merged_modules,
        "merged_parameters": merged_parameters,
        "adapter_parameters": adapter_parameters,
    }

class RayEmbedding(nn.Module):
    """Per-token ray direction embedding for VGGT patches.

    Computes a normalized ray direction for each patch center using camera
    intrinsics (from cam_params), then encodes it via Fourier features + MLP.
    Output is added to KV in cross-attention, giving each token a 3D spatial identity.

    VGGT: 518x518 image, patch_size=14 → 37x37 = 1369 patches.
    """

    def __init__(self, out_dim: int = 1024, num_freqs: int = 16,
                 hidden_dim: int = 256, grid_size: int = 37):
        super().__init__()
        self.grid_size = grid_size
        # Fourier encoding: 3D ray dir → num_freqs learned projections
        self.fourier = nn.Linear(3, num_freqs, bias=False)
        fourier_out = num_freqs * 2 + 3  # sin + cos + raw
        self.mlp = nn.Sequential(
            nn.Linear(fourier_out, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

        # Pre-compute normalized patch center coordinates (u, v) in [-1, 1]
        # patch centers: (0.5, 1.5, ..., 36.5) / 37 * 2 - 1
        coords = (torch.arange(grid_size).float() + 0.5) / grid_size * 2 - 1
        grid_v, grid_u = torch.meshgrid(coords, coords, indexing='ij')  # (H, W)
        # (P, 2) where P = grid_size^2
        self.register_buffer('patch_uv', torch.stack([grid_u.flatten(), grid_v.flatten()], dim=-1))

    def forward(self, cam_params: torch.Tensor, frame_indices: torch.Tensor):
        """
        Args:
            cam_params: (S, 9) — [T(3), quat(4), inv_focal_x, inv_focal_y]
                inv_focal = tan(fov/2), so focal = 1 / inv_focal (in normalized coords)
            frame_indices: (num_tokens,) — which frame each token belongs to
        Returns:
            ray_pe: (num_tokens, out_dim)
        """
        # inv_focal = tan(fov/2) in normalized image coords
        # For a pixel at normalized coord u ∈ [-1, 1]: dx = u * inv_focal
        inv_focal = cam_params[:, 7:9]  # (S, 2) — [inv_fx, inv_fy]

        # Compute ray directions for all patches per frame
        # patch_uv: (P, 2), inv_focal: (S, 2)
        P = self.patch_uv.shape[0]
        uv = self.patch_uv.unsqueeze(0).expand(cam_params.shape[0], -1, -1)  # (S, P, 2)
        inv_f = inv_focal.unsqueeze(1).expand(-1, P, -1)  # (S, P, 2)

        dx = uv[..., 0] * inv_f[..., 0]  # (S, P)
        dy = uv[..., 1] * inv_f[..., 1]  # (S, P)
        dz = torch.ones_like(dx)

        ray_dir = torch.stack([dx, dy, dz], dim=-1)  # (S, P, 3)
        ray_dir = F.normalize(ray_dir, dim=-1)  # normalize to unit vector

        # Flatten to (S*P, 3) then index by frame_indices
        ray_dir_flat = ray_dir.reshape(-1, 3)  # (S*P, 3)

        # frame_indices maps each token to its frame, and tokens are ordered
        # as frame0_patch0, frame0_patch1, ..., frame1_patch0, ...
        # so ray_dir_flat is already in the right order
        ray_dir_tokens = ray_dir_flat[:frame_indices.shape[0]]

        # Fourier encode + MLP
        proj = self.fourier(ray_dir_tokens)
        fourier = torch.cat([proj.sin(), proj.cos(), ray_dir_tokens], dim=-1)
        return self.mlp(fourier)


class CameraPE(nn.Module):
    """Camera Positional Encoding using learned Fourier features + MLP.

    Takes raw VGGT pose_enc (S, 9): [T(3), quat(4), tan(fov/2)(2)]
    and produces FiLM modulation parameters (gamma, beta).
    Shared across all CA layers since camera params are the same.

    Last layer is zero-initialized so gamma=0, beta=0 at start.
    The outer gate (init=0) guarantees zero effect regardless.
    """

    def __init__(self, cam_dim: int = 9, num_freqs: int = 8,
                 hidden_dim: int = 256, out_dim: int = 1024):
        super().__init__()
        self.fourier = nn.Linear(cam_dim, num_freqs, bias=False)
        fourier_out = num_freqs * 2 + cam_dim  # sin + cos + raw
        self.mlp = nn.Sequential(
            nn.Linear(fourier_out, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim * 2),  # gamma + beta
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, cam_params: torch.Tensor):
        """
        Args:
            cam_params: (S, 9)
        Returns:
            gamma: (S, out_dim), beta: (S, out_dim)
        """
        proj = self.fourier(cam_params)
        fourier = torch.cat([proj.sin(), proj.cos(), cam_params], dim=-1)
        out = self.mlp(fourier)
        gamma, beta = out.chunk(2, dim=-1)
        return gamma, beta


class VGGTEncoder(nn.Module):
    """
    Frozen VGGT encoder wrapper.
    Extracts multi-layer features [4, 11, 17, 23] + camera parameters.
    """
    # VGGT layer indices to extract (DPT/SpatialStack convention)
    # Deepstack uses [11, 17, 23]; layer 23 shared with CameraFiLMCrossAttn
    LAYER_INDICES = [4, 11, 17, 23]
    DEEPSTACK_LAYERS = [11, 17, 23]

    def __init__(self):
        super().__init__()
        self.vggt = None
        self.patch_start_idx = None
        self.enable_strict_fastpath = False

    def load_model(self, model_path: str):
        from vggt.models.vggt import VGGT
        if Path(model_path).name == "vggt_config.json":
            self.vggt = VGGT(**json.loads(Path(model_path).read_text()))
        else:
            self.vggt = VGGT.from_pretrained(model_path)
        for param in self.vggt.parameters():
            param.requires_grad = False
        self.patch_start_idx = self.vggt.aggregator.patch_start_idx
        install_sync_free_vggt_rope(self.vggt.aggregator.rope)

    @torch.no_grad()
    def forward(self, images: torch.Tensor):
        """
        Args:
            images: (S, 3, H, W) for one scene, or
                (B, S, 3, H, W) for a batch of independent scenes.
        Returns:
            For 4-D input, tensors retain the legacy `(S, ...)` shapes. For
            5-D input, tensors use `(B, S, ...)`; the batch axis never enters
            VGGT global attention, so scenes remain independent.
            num_patches_per_frame: int
        """
        if images.ndim not in (4, 5):
            raise ValueError(
                "VGGT images must have shape (S,C,H,W) or (B,S,C,H,W), "
                f"got {tuple(images.shape)}"
            )
        squeeze_batch = images.ndim == 4
        if squeeze_batch:
            images = images.unsqueeze(0)
        if next(self.vggt.parameters()).device != images.device:
            self.vggt = self.vggt.to(images.device)
        self.vggt.eval()
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        with torch.amp.autocast('cuda', dtype=dtype):
            rope_context_token = None
            if self.enable_strict_fastpath:
                aggregator = self.vggt.aggregator
                rope_context_token = _VGGT_ROPE_MAX_POSITION.set(
                    derive_vggt_rope_max_position(
                        images.shape[-2],
                        images.shape[-1],
                        aggregator.patch_size,
                        aggregator.patch_start_idx,
                    )
                )
            try:
                aggregated_tokens_list, patch_start_idx = self.vggt.aggregator(images)
            finally:
                if rope_context_token is not None:
                    _VGGT_ROPE_MAX_POSITION.reset(rope_context_token)

            # Extract multi-layer features (patch tokens only, excluding camera/register)
            multi_layer_features = {}
            for idx in self.LAYER_INDICES:
                multi_layer_features[idx] = aggregated_tokens_list[idx][
                    :, :, patch_start_idx:
                ]

            # Extract camera latent: token 0 (camera token) from layer 23
            # Token layout: [camera(1), register(4), patches(P)]
            camera_latent = aggregated_tokens_list[23][:, :, 0:1, :]

            # Camera params via camera head
            cam_params = None
            if self.vggt.camera_head is not None:
                with torch.amp.autocast('cuda', enabled=False):
                    self.vggt.camera_head.float()
                    # The aggregator only materializes its cached layers (4/11/17/23) and
                    # returns None for the rest so layer indices stay stable. camera_head
                    # reads only [-1] (=23, always cached), so skipping the Nones here is
                    # numerically identical to floating a fully-materialized list.
                    if not squeeze_batch and images.shape[0] > 1:
                        # Keep camera prediction on its legacy B=1 kernel path.
                        # The camera parameters condition downstream FiLM, and
                        # batching this small head introduces avoidable floating-
                        # point drift even though scenes remain isolated.
                        pose_parts = []
                        for batch_index in range(images.shape[0]):
                            agg_float = [
                                None
                                if tensor is None
                                else tensor[batch_index : batch_index + 1].float()
                                for tensor in aggregated_tokens_list
                            ]
                            pose_parts.append(
                                self.vggt.camera_head(agg_float)[-1]
                            )
                        pose_enc = torch.cat(pose_parts, dim=0)
                    else:
                        agg_float = [
                            None if tensor is None else tensor.float()
                            for tensor in aggregated_tokens_list
                        ]
                        pose_enc = self.vggt.camera_head(agg_float)[-1]
                    fov = pose_enc[..., 7:9]
                    inv_focal = torch.clamp(torch.tan(fov / 2.0), min=0.01, max=10.0)
                    cam_params = torch.cat([pose_enc[..., :7], inv_focal], dim=-1)

        num_patches_per_frame = multi_layer_features[self.LAYER_INDICES[0]].shape[-2]
        if squeeze_batch:
            multi_layer_features = {
                idx: feature.squeeze(0)
                for idx, feature in multi_layer_features.items()
            }
            camera_latent = camera_latent.squeeze(0)
            if cam_params is not None:
                cam_params = cam_params.squeeze(0)
        return multi_layer_features, camera_latent, cam_params, num_patches_per_frame


def can_batch_single_frame_scenes(
    frame_counts: Sequence[int], microbatch_size: int
) -> bool:
    """Backward-compatible predicate for the original Bridge fast path."""

    return (
        int(microbatch_size) > 1
        and len(frame_counts) > 1
        and all(int(count) == 1 for count in frame_counts)
    )


def can_batch_equal_frame_count_scenes(
    frame_counts: Sequence[int], microbatch_size: int
) -> bool:
    """Return whether at least two independent equal-view scenes can be grouped.

    VGGT's 5-D input contract is ``(B, S, C, H, W)``.  Attention spans the
    ``S`` frames inside one scene but never the ``B`` scene axis, so only scenes
    with the same ``S`` can share one call without padding or mixing context.
    """

    if int(microbatch_size) <= 1:
        return False
    seen = set()
    for count in frame_counts:
        count = int(count)
        if count in seen:
            return True
        seen.add(count)
    return False


def encode_vggt_scenes(
    encoder: VGGTEncoder,
    images: torch.Tensor,
    frame_counts: Sequence[int],
    microbatch_size: int = 1,
    require_single_frame_scenes: bool = False,
):
    """Encode flattened scene images while preserving scene boundaries/order.

    Independent scenes with the same frame count are grouped on VGGT's batch
    axis.  Frames from different scenes never share attention. Mixed-view
    batches are restored to their original scene/frame order after encoding;
    singleton frame-count groups retain the legacy one-scene call path.
    """

    counts = tuple(int(count) for count in frame_counts)
    if images.ndim != 4:
        raise ValueError(
            f"Flattened VGGT images must be 4-D, got {tuple(images.shape)}"
        )
    if not counts or any(count < 1 for count in counts):
        raise ValueError(f"Invalid VGGT frame counts: {counts}")
    if sum(counts) != images.shape[0]:
        raise ValueError(
            "VGGT frame-count mismatch: "
            f"sum={sum(counts)} images={images.shape[0]}"
        )
    if require_single_frame_scenes and any(count != 1 for count in counts):
        raise RuntimeError(
            "VGGT single-frame scene contract violated: "
            f"frame_counts={counts}"
        )
    microbatch_size = int(microbatch_size)
    if microbatch_size < 1:
        raise ValueError("VGGT microbatch size must be positive")

    scene_images = list(torch.split(images, counts, dim=0))
    scene_multi_layer = {
        idx: [None] * len(counts) for idx in encoder.LAYER_INDICES
    }
    scene_camera_latent = [None] * len(counts)
    scene_cam_params = [None] * len(counts)
    camera_is_available = None

    def store_outputs(
        scene_indices,
        multi_layer,
        camera_latent,
        camera_params,
        *,
        batched,
    ):
        nonlocal camera_is_available
        present = camera_params is not None
        if camera_is_available is None:
            camera_is_available = present
        elif camera_is_available != present:
            raise RuntimeError("VGGT camera head availability changed within a batch")

        if batched:
            if camera_latent.shape[0] != len(scene_indices):
                raise RuntimeError(
                    "VGGT batched output does not match grouped scene count"
                )
            for group_index, scene_index in enumerate(scene_indices):
                for idx in encoder.LAYER_INDICES:
                    scene_multi_layer[idx][scene_index] = multi_layer[idx][
                        group_index
                    ]
                scene_camera_latent[scene_index] = camera_latent[group_index]
                if present:
                    scene_cam_params[scene_index] = camera_params[group_index]
            return

        if len(scene_indices) != 1:
            raise RuntimeError("A serial VGGT call must describe exactly one scene")
        scene_index = scene_indices[0]
        for idx in encoder.LAYER_INDICES:
            scene_multi_layer[idx][scene_index] = multi_layer[idx]
        scene_camera_latent[scene_index] = camera_latent
        if present:
            scene_cam_params[scene_index] = camera_params

    if microbatch_size == 1:
        groups = [[scene_index] for scene_index in range(len(counts))]
    else:
        indices_by_frame_count = {}
        for scene_index, frame_count in enumerate(counts):
            indices_by_frame_count.setdefault(frame_count, []).append(scene_index)
        groups = [
            scene_indices[start : start + microbatch_size]
            for scene_indices in indices_by_frame_count.values()
            for start in range(0, len(scene_indices), microbatch_size)
        ]

    for scene_indices in groups:
        if len(scene_indices) == 1:
            multi_layer, camera_latent, camera_params, _ = encoder(
                scene_images[scene_indices[0]]
            )
            store_outputs(
                scene_indices,
                multi_layer,
                camera_latent,
                camera_params,
                batched=False,
            )
        else:
            grouped_images = torch.stack(
                [scene_images[scene_index] for scene_index in scene_indices],
                dim=0,
            )
            multi_layer, camera_latent, camera_params, _ = encoder(
                grouped_images
            )
            store_outputs(
                scene_indices,
                multi_layer,
                camera_latent,
                camera_params,
                batched=True,
            )

    merged_features = {}
    for idx, features in scene_multi_layer.items():
        if any(feature is None for feature in features):
            raise RuntimeError(f"VGGT layer {idx} is missing a scene output")
        max_patches = max(feature.shape[1] for feature in features)
        merged_features[idx] = torch.cat(
            [
                F.pad(
                    feature,
                    (0, 0, 0, max_patches - feature.shape[1]),
                    value=0.0,
                )
                if feature.shape[1] < max_patches
                else feature
                for feature in features
            ],
            dim=0,
        )
    return (
        merged_features,
        torch.cat(scene_camera_latent, dim=0),
        torch.cat(scene_cam_params, dim=0) if camera_is_available else None,
    )


class VGGTCrossAttentionLayer(nn.Module):
    """
    Single Cross-Attention layer with FiLM modulation.
    Independent params: vggt_proj, norms, cross_attn, gate_mlp.
    Camera FiLM (gamma, beta) is computed externally and passed in.
    """

    def __init__(self, qwen_vit_dim: int = 1024, vggt_dim: int = 2048,
                 num_heads: int = 8, gate_hidden_dim: int = 128, gate_scale: float = 2.0):
        super().__init__()
        self.vggt_proj = nn.Linear(vggt_dim, qwen_vit_dim)
        self.norm_q = nn.LayerNorm(qwen_vit_dim)
        self.norm_kv = nn.LayerNorm(qwen_vit_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=qwen_vit_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(qwen_vit_dim, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, 1),
        )
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)
        self.gate_scale = gate_scale

    def forward(self, qwen_feat: torch.Tensor, vggt_feat: torch.Tensor,
                gamma_per_token: Optional[torch.Tensor] = None,
                beta_per_token: Optional[torch.Tensor] = None,
                ray_pe: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            qwen_feat: (seq_len, qwen_vit_dim)
            vggt_feat: (num_vggt_tokens, vggt_dim)
            gamma_per_token: (num_vggt_tokens, qwen_vit_dim) — FiLM scale, pre-computed
            beta_per_token: (num_vggt_tokens, qwen_vit_dim) — FiLM shift, pre-computed
            ray_pe: (num_vggt_tokens, qwen_vit_dim) — per-token ray direction embedding
        Returns:
            (seq_len, qwen_vit_dim)
        """
        q = self.norm_q(qwen_feat).unsqueeze(0)
        kv = self.norm_kv(self.vggt_proj(vggt_feat))

        if gamma_per_token is not None and beta_per_token is not None:
            kv = (1 + gamma_per_token) * kv + beta_per_token

        if ray_pe is not None:
            kv = kv + ray_pe

        kv = kv.unsqueeze(0)
        ca_out, _ = self.cross_attn(query=q, key=kv, value=kv)
        # Per-token gate: ca_out reflects VGGT's contribution to each Q position
        gate_value = self.gate_scale * torch.tanh(self.gate_mlp(ca_out[0]))  # (seq_len, 1)
        return qwen_feat + gate_value * ca_out[0]


class VGGTCrossAttention(nn.Module):
    """
    Multi-layer Cross-Attention with shared CameraPE.

    4 independent CA layers corresponding to VGGT layers [4, 11, 17, 23]:
      - layers[0..2]: fuse with QwenViT deepstack layers [8, 16, 24]
      - layers[3]: fuse with QwenViT final output (before merger)

    CameraPE is shared — gamma/beta computed once from cam_params.
    """
    # Mapping: vggt_layer_idx -> ca_layer_index
    VGGT_LAYER_INDICES = VGGTEncoder.LAYER_INDICES  # [4, 11, 17, 23]

    def __init__(self, qwen_vit_dim: int = 1024, vggt_dim: int = 2048,
                 num_heads: int = 8, cam_dim: int = 9, gate_hidden_dim: int = 128):
        super().__init__()
        self.camera_pe = CameraPE(cam_dim=cam_dim, out_dim=qwen_vit_dim)
        self.ray_emb = RayEmbedding(out_dim=qwen_vit_dim)
        self.layers = nn.ModuleList([
            VGGTCrossAttentionLayer(
                qwen_vit_dim=qwen_vit_dim, vggt_dim=vggt_dim,
                num_heads=num_heads, gate_hidden_dim=gate_hidden_dim,
                gate_scale=6.0 if i == len(self.VGGT_LAYER_INDICES) - 1 else 2.0,
            )
            for i in range(len(self.VGGT_LAYER_INDICES))
        ])

    def compute_film(self, cam_params: torch.Tensor, frame_indices: torch.Tensor):
        """Compute FiLM gamma/beta once, broadcast to token level.
        Args:
            cam_params: (S, 9)
            frame_indices: (num_vggt_tokens,)
        Returns:
            gamma_per_token: (num_vggt_tokens, qwen_vit_dim)
            beta_per_token: (num_vggt_tokens, qwen_vit_dim)
        """
        gamma, beta = self.camera_pe(cam_params)  # (S, d)
        gamma_per_token = gamma[frame_indices]
        beta_per_token = beta[frame_indices]
        return gamma_per_token, beta_per_token

    def compute_ray_pe(self, cam_params: torch.Tensor, frame_indices: torch.Tensor):
        """Compute per-token ray direction embedding.
        Args:
            cam_params: (S, 9)
            frame_indices: (num_vggt_tokens,)
        Returns:
            ray_pe: (num_vggt_tokens, qwen_vit_dim)
        """
        return self.ray_emb(cam_params, frame_indices)

    def forward_layer(self, layer_idx: int, qwen_feat: torch.Tensor,
                      vggt_feat: torch.Tensor,
                      gamma_per_token: Optional[torch.Tensor] = None,
                      beta_per_token: Optional[torch.Tensor] = None,
                      ray_pe: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Run a single CA layer by index."""
        return self.layers[layer_idx](qwen_feat, vggt_feat, gamma_per_token, beta_per_token, ray_pe)


class DistillProjector(nn.Module):
    """Trainable projector for student side: LN → Linear → GELU → Linear → d."""

    def __init__(self, in_dim: int, out_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim * 4),
            nn.GELU(),
            nn.Linear(out_dim * 4, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, in_dim) → (N, out_dim)"""
        return self.net(x)


class GeometryFeatureMerger(nn.Module):
    """Merge VGGT geometry features with 2x2 spatial merge to match Qwen post-merger tokens.

    Takes VGGT features (n_image, gh, gw, context_dim) and produces
    (n_image, gh/2, gw/2, output_dim) via RMSNorm + 2x2 group + MLP.

    This replaces the cross-attention path — VGGT features are directly
    projected to LLM hidden dimension for deepstack injection.

    Parameters:
        output_dim: 3584 (Qwen3-VL LLM hidden = config.vision_config.out_hidden_size)
        hidden_dim: 4096
        context_dim: 2048 (VGGT feature dim)
        spatial_merge_size: 2
    """

    def __init__(self, output_dim: int = 3584, hidden_dim: int = 4096,
                 context_dim: int = 2048, spatial_merge_size: int = 2):
        super().__init__()
        self.context_dim = context_dim
        self.merge_size = spatial_merge_size
        self.input_dim = context_dim * (spatial_merge_size ** 2)

        # LayerNorm before spatial grouping (per-token, before concat)
        self.ln = nn.LayerNorm(context_dim, eps=1e-6)
        # MLP: (context_dim * merge_size^2) -> hidden_dim -> output_dim
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        # Zero-init last linear so VGGT deepstack starts from zero,
        # not disrupting the existing ViT deepstack signal
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def reset_zero_init(self):
        """Re-apply zero-init after from_pretrained's _init_weights overrides it."""
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (n_image, gh, gw, context_dim) — VGGT features reshaped to spatial grid

        Returns:
            (n_image, gh//2, gw//2, output_dim) — merged features matching Qwen post-merger tokens
        """
        n_image, gh, gw, dim = x.shape

        # Trim to even grid (should already be even from data pipeline, but be safe)
        gh = (gh // self.merge_size) * self.merge_size
        gw = (gw // self.merge_size) * self.merge_size
        x = x[:, :gh, :gw, :]

        # Reshape into 2x2 merge blocks
        x = x.reshape(n_image, gh // self.merge_size, self.merge_size,
                       gw // self.merge_size, self.merge_size, dim)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()  # (n, gh/2, gw/2, 2, 2, dim)

        # Apply LayerNorm then flatten merge block
        x = self.ln(x).reshape(-1, self.input_dim)  # (n * gh/2 * gw/2, dim * 4)

        # MLP projection
        x = self.mlp(x)  # (n * gh/2 * gw/2, output_dim)

        # Reshape back to spatial
        x = x.reshape(n_image, gh // self.merge_size, gw // self.merge_size, -1)
        return x


class DistillLoss(nn.Module):
    """Distillation loss: student projector + frozen teacher LN → mean-pool → cosine.

    Teacher side has NO trainable MLP — only a frozen LayerNorm + Linear
    to provide stable targets. Student side learns to match.

    Two distillation points:
      - ViT block 22 ↔ VGGT layer 17
      - ViT block 26 ↔ VGGT layer 23
    """
    # Which ViT blocks to tap, and which VGGT layers they pair with
    DISTILL_PAIRS = [(22, 17), (26, 23)]

    def __init__(self, student_dim: int = 1152, teacher_dim: int = 2048,
                 proj_dim: int = 256):
        super().__init__()
        # Student: trainable MLP projector
        self.student_projs = nn.ModuleList([
            DistillProjector(student_dim, proj_dim)
            for _ in self.DISTILL_PAIRS
        ])
        # Teacher: LN + Linear (trainable/frozen controlled by set_model)
        self.teacher_projs = nn.ModuleList()
        for _ in self.DISTILL_PAIRS:
            proj = nn.Sequential(
                nn.LayerNorm(teacher_dim),
                nn.Linear(teacher_dim, proj_dim),
            )
            self.teacher_projs.append(proj)

    def forward(self, student_hiddens: Dict[int, torch.Tensor],
                teacher_features: Dict[int, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            student_hiddens: {block_idx: (N, student_dim)} — QwenViT hidden states
            teacher_features: {vggt_layer_idx: (M, teacher_dim)} — VGGT features
        Returns:
            scalar distillation loss
        """
        loss = None
        count = 0
        for i, (vit_idx, vggt_idx) in enumerate(self.DISTILL_PAIRS):
            if vit_idx not in student_hiddens or vggt_idx not in teacher_features:
                continue
            s = self.student_projs[i](student_hiddens[vit_idx])   # (N, d)
            t = self.teacher_projs[i](teacher_features[vggt_idx].detach())  # (M, d)
            # Mean-pool → L2 normalize → cosine loss
            s_pool = F.normalize(s.mean(dim=0), dim=-1)   # (d,)
            t_pool = F.normalize(t.mean(dim=0), dim=-1)   # (d,)
            pair_loss = 1.0 - (s_pool * t_pool).sum()
            loss = pair_loss if loss is None else loss + pair_loss
            count += 1
        if loss is None:
            return torch.tensor(0.0, device=next(iter(student_hiddens.values())).device)
        return loss / count


class CameraFiLMCrossAttn(nn.Module):
    """Camera-FiLM Cross-Attention fusion module (adapted from SpaceMind CGMF).

    Placed before ViT merger (dv=1152). Uses VGGT layer 23 spatial tokens + camera latent.

    Camera is used 3 times (same as CGMF):
      1. FiLM: camera rewrites spatial K/V (replaces geoMLP)
      2. Memory: camera token directly attended by visual queries
      3. Gate: camera controls geometry residual injection strength

    Zero-init strategy ensures f_fused = fv at initialization.
    """

    def __init__(self, dv: int = 1152, ds: int = 2048, da: int = 2048, num_heads: int = 16):
        super().__init__()
        self.dv = dv
        self.ds = ds
        self.da = da

        # Step 1: Layer norms + projections to shared attention space
        self.ln_v = nn.LayerNorm(dv)
        self.ln_s = nn.LayerNorm(ds)
        self.q_proj = nn.Linear(dv, da)    # 1152 → 2048
        self.k_proj = nn.Linear(ds, da)    # 2048 → 2048
        self.v_proj = nn.Linear(ds, da)    # 2048 → 2048
        self.c_proj = nn.Linear(ds, da)    # 2048 → 2048

        # Step 2: Camera FiLM (replaces geoMLP + twMLP from CGMF)
        self.film_gamma = nn.Linear(ds, ds)  # camera → γ
        self.film_beta = nn.Linear(ds, ds)   # camera → β
        self.film_gamma_scale = 0.1
        # Zero-init: FiLM starts as (1+0)*LN(s) + 0 = LN(s)
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)

        # Step 3: Multi-head cross-attention (with camera in memory)
        self.attn = nn.MultiheadAttention(da, num_heads, batch_first=True)

        # Step 4: Output projection + SwiGLU gate
        self.out_proj = nn.Linear(da, dv)    # 2048 → 1152
        self.out_ln = nn.LayerNorm(dv)
        self.res_proj = nn.Linear(dv, dv)    # 1152 → 1152
        self.gate_u = nn.Linear(dv, dv)      # dv → dv (SwiGLU gate branch)
        self.gate_v = nn.Linear(dv, dv)      # dv → dv (SwiGLU value branch)
        # res_proj zero-init: ensures Δ=0 at start (strict identity)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.res_proj.bias)
        # gate_u/gate_v: default init (Kaiming uniform), no special treatment needed
        # identity behavior is guaranteed by res_proj=0, not by gate init

    def reset_zero_init(self):
        """Re-apply zero-init after from_pretrained's _init_weights overrides it."""
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.res_proj.bias)

    def forward(self, fv: torch.Tensor, fs: torch.Tensor, fc: torch.Tensor) -> torch.Tensor:
        """
        Args:
            fv: (BT, Mv, 1152)  — ViT pre-merger hidden_states
            fs: (BT, Ms, 2048)  — VGGT layer 23 spatial tokens
            fc: (BT, 1, 2048)   — VGGT camera latent

        Returns:
            f_fused: (BT, Mv, 1152) — fused features, same shape as fv
        """
        # Step 1: Camera FiLM modulates spatial → then project K/V (in model dtype)
        gamma = torch.tanh(self.film_gamma(fc))              # (BT, 1, 2048), bounded [-1,1]
        beta = self.film_beta(fc)                            # (BT, 1, 2048)
        s_hat = (1 + gamma) * self.ln_s(fs) + beta          # (BT, Ms, 2048)

        Q = self.q_proj(self.ln_v(fv))                      # (BT, Mv, 2048)
        K = self.k_proj(s_hat)                               # (BT, Ms, 2048)
        V = self.v_proj(s_hat)                               # (BT, Ms, 2048)
        C = self.c_proj(fc)                                  # (BT, 1, 2048)

        # Step 2: Cross-attn in model dtype
        K_mem = torch.cat([C, K], dim=1)                     # (BT, 1+Ms, 2048)
        V_mem = torch.cat([C, V], dim=1)                     # (BT, 1+Ms, 2048)
        attn_out, _ = self.attn(Q, K_mem, V_mem)             # (BT, Mv, 2048)

        # Step 3: SwiGLU on cross-attention output + residual
        # Normalize attn_out before SwiGLU, reuse out_proj to project da→dv first
        attn_proj = self.out_ln(self.out_proj(attn_out))                    # (BT, Mv, dv)
        swiglu = F.silu(self.gate_u(attn_proj)) * self.gate_v(attn_proj)   # (BT, Mv, dv)
        f_fused = self.res_proj(swiglu) + fv                               # (BT, Mv, dv)

        return f_fused
