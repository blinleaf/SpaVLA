"""Small, testable helpers for Bridge action-expert training.

The helpers in this module deliberately avoid importing the training entrypoint so
they can be exercised without constructing the full Qwen/VGGT model.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Iterator

import torch
import torch.distributed as dist
from torch import nn


ALLOWED_FLOW_CHECKPOINT_UNEXPECTED_PREFIXES = (
    "vlm.base_model.model.model.visual.vggt_encoder.vggt",
    "vlm.model.visual.vggt_encoder.vggt",
)


def validate_flow_checkpoint_keys(
    missing: list[str] | tuple[str, ...],
    unexpected: list[str] | tuple[str, ...],
) -> dict[str, list[str]]:
    """Fail closed on incomplete or incompatible Stage-3 initialization.

    VGGT backbone tensors are the one intentional exception: the runtime
    constructs/reloads the official frozen VGGT separately. Adapter-form
    checkpoints use the PEFT-prefixed spelling while merged full checkpoints
    use the bare VLM spelling. Everything else must match so a nominal warm
    start cannot silently become a partially initialized action expert.
    """

    real_missing = sorted(key for key in missing if "vggt_encoder" not in key)
    allowed_unexpected = sorted(
        key
        for key in unexpected
        if key.startswith(ALLOWED_FLOW_CHECKPOINT_UNEXPECTED_PREFIXES)
    )
    invalid_unexpected = sorted(set(unexpected) - set(allowed_unexpected))
    if real_missing or invalid_unexpected:
        raise RuntimeError(
            "Stage-3 checkpoint contract mismatch: "
            f"real_missing={real_missing[:20]}, "
            f"invalid_unexpected={invalid_unexpected[:20]}"
        )
    return {
        "real_missing": real_missing,
        "allowed_unexpected": allowed_unexpected,
        "invalid_unexpected": invalid_unexpected,
    }


def is_global_rank_zero() -> bool:
    """Return True only for distributed global rank zero.

    ``local_rank == 0`` is not sufficient for multi-node jobs because every node
    has a local rank zero process. Torchrun exports the global ``RANK`` before
    torch.distributed is initialized, so it is also safe during model startup.
    """

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    rank = os.environ.get("RANK")
    if rank is not None:
        try:
            return int(rank) == 0
        except ValueError:
            return False
    return True


def global_rank0_print(*args, **kwargs) -> None:
    if is_global_rank_zero():
        print(*args, **kwargs)


def repair_vision_inv_freq(rope: nn.Module) -> tuple[bool, bool, float]:
    """Repair a corrupted Qwen vision RoPE cache.

    The theoretical cache is positive, finite, and at most one. Comparing with
    the formula also catches the observed finite-but-garbage values (~1e31).

    Returns:
        ``(is_valid_after_repair, repaired, absmax)``.
    """

    inv_freq = getattr(rope, "inv_freq", None)
    dim = getattr(rope, "_dim", None)
    theta = getattr(rope, "_theta", None)
    if inv_freq is None or dim is None or theta is None:
        return False, False, float("nan")
    if inv_freq.device.type == "meta":
        return False, False, float("nan")

    expected_fp32 = 1.0 / (
        float(theta)
        ** (
            torch.arange(
                0,
                int(dim),
                2,
                dtype=torch.float32,
                device=inv_freq.device,
            )
            / int(dim)
        )
    )
    expected = expected_fp32.to(dtype=inv_freq.dtype)
    valid = (
        inv_freq.shape == expected.shape
        and bool(torch.isfinite(inv_freq).all())
        and bool((inv_freq > 0).all())
        and bool((inv_freq.float() <= 1.0 + 1e-6).all())
        and bool(torch.allclose(inv_freq, expected, rtol=2e-3, atol=1e-6))
    )
    repaired = not valid
    if repaired:
        with torch.no_grad():
            inv_freq.copy_(expected)

    valid_after = (
        bool(torch.isfinite(inv_freq).all())
        and bool((inv_freq > 0).all())
        and bool((inv_freq.float() <= 1.0 + 1e-6).all())
    )
    absmax = float(inv_freq.detach().float().abs().max())
    return valid_after, repaired, absmax


def configure_dino_backbone(flow_model: nn.Module, tune_dino: bool) -> dict[str, int]:
    """Apply and validate the requested DINO backbone trainability."""

    encoder = getattr(flow_model, "dino_encoder", None)
    backbone = getattr(encoder, "dino", None) if encoder is not None else None
    if backbone is None:
        return {"total": 0, "trainable": 0}

    for parameter in backbone.parameters():
        parameter.requires_grad = bool(tune_dino)

    total = sum(parameter.numel() for parameter in backbone.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in backbone.parameters()
        if parameter.requires_grad
    )
    expected = total if tune_dino else 0
    if trainable != expected:
        raise RuntimeError(
            "DINO trainability invariant failed: "
            f"tune_dino={tune_dino}, trainable={trainable:,}, total={total:,}"
        )
    return {"total": total, "trainable": trainable}


def replace_dino_backbone(
    flow_model: nn.Module,
    pretrained_backbone: nn.Module,
) -> dict[str, int]:
    """Strictly replace only the action-side DINO backbone weights.

    The surrounding scene tokenizer (projection, layer fusion, queries and
    resampler) deliberately remains loaded from the Stage-3 checkpoint.
    """

    encoder = getattr(flow_model, "dino_encoder", None)
    target = getattr(encoder, "dino", None) if encoder is not None else None
    if target is None:
        raise ValueError("Flow model has no dino_encoder.dino backbone to replace")

    source_state = pretrained_backbone.state_dict()
    target_state = target.state_dict()
    if source_state.keys() != target_state.keys():
        missing = sorted(target_state.keys() - source_state.keys())
        unexpected = sorted(source_state.keys() - target_state.keys())
        raise RuntimeError(
            "Pretrained DINO architecture does not match the action backbone: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}"
        )
    mismatched = [
        key
        for key, tensor in source_state.items()
        if tensor.shape != target_state[key].shape
    ]
    if mismatched:
        raise RuntimeError(
            "Pretrained DINO tensor shapes do not match the action backbone: "
            f"{mismatched[:10]}"
        )

    target.load_state_dict(source_state, strict=True)
    return {
        "tensors": len(source_state),
        "parameters": sum(tensor.numel() for tensor in source_state.values()),
    }


def _safetensor_files_and_keys(
    checkpoint_dir: str | os.PathLike[str],
) -> tuple[dict[str, list[str]], int]:
    checkpoint_dir = Path(checkpoint_dir)
    index_path = checkpoint_dir / "model.safetensors.index.json"
    single_path = checkpoint_dir / "model.safetensors"

    if index_path.exists():
        with index_path.open() as handle:
            weight_map = json.load(handle)["weight_map"]
        by_file: dict[str, list[str]] = {}
        for key, filename in weight_map.items():
            by_file.setdefault(filename, []).append(key)
        return by_file, len(weight_map)

    if single_path.exists():
        from safetensors import safe_open

        with safe_open(single_path, framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
        return {single_path.name: keys}, len(keys)

    raise FileNotFoundError(
        f"No model.safetensors or model.safetensors.index.json in {checkpoint_dir}"
    )


def iter_safetensor_tensors(
    checkpoint_dir: str | os.PathLike[str],
    predicate: Callable[[str], bool],
) -> tuple[Iterator[tuple[str, torch.Tensor]], int, int]:
    """Yield selected checkpoint tensors one at a time.

    Unlike ``safetensors.torch.load_file``, this does not materialize unrelated
    action-expert tensors before filtering.
    """

    checkpoint_dir = Path(checkpoint_dir)
    by_file, total_count = _safetensor_files_and_keys(checkpoint_dir)
    selected_count = sum(
        1 for keys in by_file.values() for key in keys if predicate(key)
    )

    def _iterator() -> Iterator[tuple[str, torch.Tensor]]:
        from safetensors import safe_open

        for filename, keys in by_file.items():
            selected_keys = [key for key in keys if predicate(key)]
            if not selected_keys:
                continue
            with safe_open(
                checkpoint_dir / filename,
                framework="pt",
                device="cpu",
            ) as handle:
                for key in selected_keys:
                    yield key, handle.get_tensor(key)

    return _iterator(), selected_count, total_count


def load_selected_safetensors(
    model: nn.Module,
    checkpoint_dir: str | os.PathLike[str],
    predicate: Callable[[str], bool],
) -> dict[str, object]:
    """Copy selected safetensors directly into an existing module.

    Tensors are copied in place instead of building a multi-gigabyte state dict.
    The model must already be materialized on CPU or a real accelerator device.
    """

    target_state = model.state_dict()
    tensor_iter, selected_count, total_count = iter_safetensor_tensors(
        checkpoint_dir,
        predicate,
    )
    loaded: set[str] = set()
    unexpected: list[str] = []
    shape_mismatches: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []

    with torch.no_grad():
        for key, source in tensor_iter:
            target = target_state.get(key)
            if target is None:
                unexpected.append(key)
                continue
            if target.device.type == "meta":
                raise RuntimeError(
                    f"Cannot stream {key} into a meta tensor; materialize the model first"
                )
            if tuple(target.shape) != tuple(source.shape):
                shape_mismatches.append(
                    (key, tuple(source.shape), tuple(target.shape))
                )
                continue
            target.copy_(source.to(device=target.device, dtype=target.dtype))
            loaded.add(key)

    if shape_mismatches:
        preview = ", ".join(
            f"{key}: checkpoint={source_shape}, model={target_shape}"
            for key, source_shape, target_shape in shape_mismatches[:5]
        )
        raise RuntimeError(f"Checkpoint shape mismatch(es): {preview}")

    missing_selected_targets = sorted(
        key
        for key in target_state
        if predicate(key) and key not in loaded
    )
    return {
        "loaded_keys": loaded,
        "selected_count": selected_count,
        "total_count": total_count,
        "unexpected": unexpected,
        "missing_selected_targets": missing_selected_targets,
    }


def load_full_checkpoint_state_dict(
    checkpoint_dir: str | os.PathLike[str],
) -> OrderedDict[str, torch.Tensor]:
    """Compatibility path for non-selective checkpoint loading."""

    checkpoint_dir = Path(checkpoint_dir)
    index_path = checkpoint_dir / "model.safetensors.index.json"
    single_path = checkpoint_dir / "model.safetensors"
    if index_path.exists():
        from safetensors.torch import load_file

        with index_path.open() as handle:
            weight_map = json.load(handle)["weight_map"]
        state_dict: OrderedDict[str, torch.Tensor] = OrderedDict()
        for shard in sorted(set(weight_map.values())):
            state_dict.update(load_file(checkpoint_dir / shard))
        return state_dict
    if single_path.exists():
        from safetensors.torch import load_file

        return OrderedDict(load_file(single_path))

    bin_path = checkpoint_dir / "pytorch_model.bin"
    if bin_path.exists():
        return OrderedDict(torch.load(bin_path, map_location="cpu", weights_only=False))
    return OrderedDict()


def distributed_metric_means(
    sums: dict[str, torch.Tensor],
    counts: dict[str, int],
    device: torch.device,
) -> dict[str, float]:
    """Compute globally weighted scalar means, tolerating rank-local metric keys."""

    local_keys = sorted(sums)
    if dist.is_available() and dist.is_initialized():
        gathered_keys: list[list[str] | None] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered_keys, local_keys)
        keys = sorted({key for rank_keys in gathered_keys for key in rank_keys or []})
    else:
        keys = local_keys

    means: dict[str, float] = {}
    for key in keys:
        if key in sums:
            local_sum = sums[key].detach().float().to(device)
            local_count = float(counts[key])
        else:
            local_sum = torch.zeros((), dtype=torch.float32, device=device)
            local_count = 0.0
        packed = torch.stack(
            [local_sum, torch.tensor(local_count, dtype=torch.float32, device=device)]
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        if packed[1] > 0:
            means[key] = float((packed[0] / packed[1]).cpu())
    return means
