# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import json
import logging
import pathlib
import random
import stat
import torch
import numpy as np

# ===== Compatibility patch for transformers 5.0.0 =====
# Add 'default' to ROPE_INIT_FUNCTIONS (sync code expects it)
import transformers.modeling_rope_utils
if 'default' not in transformers.modeling_rope_utils.ROPE_INIT_FUNCTIONS:
    transformers.modeling_rope_utils.ROPE_INIT_FUNCTIONS['default'] = \
        transformers.modeling_rope_utils.ROPE_INIT_FUNCTIONS['linear']
# =======================================================

import transformers
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

import trainer as _trainer_module
from trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration
)
from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from qwenvl.train.bridge_utils import (
    configure_dino_backbone,
    distributed_metric_means,
    global_rank0_print,
    is_global_rank_zero,
    load_full_checkpoint_state_dict,
    load_selected_safetensors,
    repair_vision_inv_freq,
    replace_dino_backbone,
)
from qwenvl.train.reasoning_contract import validate_reasoning_training_contract
from qwenvl.model.action_dimensions import (
    resolve_action_state_dimensions,
    validate_checkpoint_action_state_dimensions,
)
from transformers import AutoProcessor, Trainer
from transformers.trainer_utils import has_length, PREFIX_CHECKPOINT_DIR
from transformers.trainer_pt_utils import LengthGroupedSampler, DistributedLengthGroupedSampler
from qwenvl.data.balanced_sampler import SpaVLABalancedSampler

try:
    import datasets as _datasets_lib
    _has_datasets = True
except ImportError:
    _has_datasets = False

# Rename checkpoint dirs: "checkpoint-N" → "qwen3vl-checkpoint-N"
import transformers.trainer_utils
transformers.trainer_utils.PREFIX_CHECKPOINT_DIR = "qwen3vl-checkpoint"


def _validate_trusted_checkpoint_path(checkpoint_path: str) -> str:
    """Restrict legacy pickle loads to an explicit, owner-only checkpoint tree."""

    trusted_root = os.path.realpath(
        os.environ.get(
            "SPAVLA_TRUSTED_CHECKPOINT_ROOT",
            os.path.abspath("./outputs"),
        )
    )
    resolved = os.path.realpath(checkpoint_path)
    if os.path.commonpath((trusted_root, resolved)) != trusted_root:
        raise ValueError(
            f"Resume checkpoint is outside trusted root {trusted_root}: {resolved}"
        )
    if not os.path.isdir(resolved):
        raise ValueError(f"Resume checkpoint is not a directory: {resolved}")

    current_uid = os.getuid()
    for directory, dirnames, filenames in os.walk(resolved):
        for name in dirnames + filenames:
            path = os.path.join(directory, name)
            if os.path.islink(path):
                raise ValueError(f"Trusted checkpoint must not contain symlinks: {path}")
            file_stat = os.stat(path)
            if file_stat.st_uid != current_uid:
                raise ValueError(f"Checkpoint entry is not owned by uid {current_uid}: {path}")
            if file_stat.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                raise ValueError(f"Checkpoint entry is group/world writable: {path}")
    return resolved


def _load_trusted_legacy_torch_state(path: str):
    """Compatibility for self-produced pre-safetensors Trainer sidecars."""

    checkpoint_dir = _validate_trusted_checkpoint_path(os.path.dirname(path))
    resolved = os.path.realpath(path)
    if os.path.dirname(resolved) != checkpoint_dir or not stat.S_ISREG(os.stat(resolved).st_mode):
        raise ValueError(f"Invalid trusted checkpoint state file: {resolved}")
    rank0_print(
        "[resume safety] Loading a legacy self-produced state with "
        f"torch.load(weights_only=True): {resolved}"
    )
    try:
        numpy_reconstruct = np._core.multiarray._reconstruct
    except AttributeError:
        numpy_reconstruct = np.core.multiarray._reconstruct
    numpy_allowlist = [
        numpy_reconstruct,
        np.ndarray,
        np.dtype,
        type(np.dtype(np.uint32)),
    ]
    with torch.serialization.safe_globals(numpy_allowlist):
        return torch.load(resolved, map_location="cpu", weights_only=True)


def _json_safe_state(value):
    """Convert scheduler metadata to JSON without pickle."""

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_state(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"Scheduler state contains a non-JSON value: {type(value).__name__}")


def _atomic_json_dump(payload, path: str) -> None:
    temporary = f"{path}.tmp-{os.getpid()}"
    with open(temporary, "w") as handle:
        json.dump(payload, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def _effective_stage3_lr_scales(args) -> tuple[float, float]:
    """Resolve split LLM/vision scales with the legacy VLM fallback."""
    llm_scale = (
        args.llm_lr_scale
        if getattr(args, "llm_lr_scale", None) is not None
        else args.vlm_lr_scale
    )
    vision_scale = (
        args.vision_lr_scale
        if getattr(args, "vision_lr_scale", None) is not None
        else args.vlm_lr_scale
    )
    return float(llm_scale), float(vision_scale)


def _stage3_parameter_lr_group(name: str) -> str:
    """Classify a trainable Stage-3 parameter into one optimizer group."""
    if not name.startswith("vlm."):
        return "action"
    qualified_name = f".{name}."
    if ".visual." in qualified_name:
        return "vision"
    if (
        ".language_model." in qualified_name
        or ".lm_head." in qualified_name
    ):
        return "llm"
    raise RuntimeError(
        "Unknown trainable VLM parameter cannot be assigned to an LR group: "
        f"{name}"
    )


def _sync_restored_scheduler_lrs(optimizer, scheduler):
    """LambdaLR.load_state_dict restores counters, not optimizer group LRs."""
    import math
    lrs = [float(value) for value in scheduler.get_last_lr()]
    if len(lrs) != len(optimizer.param_groups) or any(
        not math.isfinite(value) or value < 0 for value in lrs
    ):
        raise ValueError("Restored scheduler LRs do not match optimizer groups")
    for group, value in zip(optimizer.param_groups, lrs):
        if torch.is_tensor(group["lr"]):
            group["lr"].fill_(value)
        else:
            group["lr"] = value
    return lrs


def _sync_restored_scheduler_lrs_lrfix(optimizer, scheduler):
    """Write the scheduler's current LRs into the optimizer groups (resume)."""
    import math
    lrs = [float(value) for value in scheduler.get_last_lr()]
    if len(lrs) != len(optimizer.param_groups) or any(
        not math.isfinite(value) or value < 0 for value in lrs
    ):
        raise ValueError("Restored scheduler LRs do not match optimizer groups")
    for group, value in zip(optimizer.param_groups, lrs):
        if torch.is_tensor(group["lr"]):
            group["lr"].fill_(value)
        else:
            group["lr"] = value
    return lrs


def _spavla_decay_lambda(start, total):
    """WSD decay phase: factor 1 up to `start`, then cosine from 1 to 0 at `total`."""
    import math

    def factor(step):
        if step <= start:
            return 1.0
        progress = min(1.0, (step - start) / max(1, total - start))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


def _spavla_lrfix_after_scheduler_load(trainer):
    """LambdaLR.load_state_dict restores the old schedule's _last_lr; recompute it from the current lambda."""
    scheduler = trainer.lr_scheduler
    if os.environ.get("SPAVLA_LR_DECAY_START"):
        scheduler._last_lr = [
            base * factor(scheduler.last_epoch)
            for factor, base in zip(scheduler.lr_lambdas, scheduler.base_lrs)
        ]
    return _sync_restored_scheduler_lrs_lrfix(trainer.optimizer, scheduler)


from transformers import TrainerCallback as _LRFixTrainerCallback


class _SpaVLALRFixCallback(_LRFixTrainerCallback):
    """Fail fast unless the LR scheduler drives the optimizer that DeepSpeed steps; keep save_steps on resume."""

    def __init__(self):
        self._reported = False

    @staticmethod
    def _base(scheduler):
        while not hasattr(scheduler, "lr_lambdas") and hasattr(scheduler, "scheduler"):
            scheduler = scheduler.scheduler
        return scheduler

    def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        if state.save_steps != args.save_steps:
            if state.is_world_process_zero:
                print(f"[lrfix] save_steps {state.save_steps} (restored from checkpoint) -> {args.save_steps}")
            state.save_steps = args.save_steps
        scheduler = self._base(lr_scheduler)
        groups, sched_groups = optimizer.param_groups, scheduler.optimizer.param_groups
        if len(groups) != len(sched_groups) or any(a is not b for a, b in zip(groups, sched_groups)):
            raise RuntimeError("[lrfix] LR scheduler is bound to a different optimizer than the one being trained")
        if state.is_world_process_zero:
            print(f"[lrfix] scheduler bound to the trained optimizer; group LRs {[float(g['lr']) for g in groups]}")

    def on_step_end(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        want = [float(x) for x in self._base(lr_scheduler).get_last_lr()]
        got = [float(g["lr"]) for g in optimizer.param_groups]
        if any(abs(a - b) > 1e-12 + 1e-6 * abs(a) for a, b in zip(want, got)):
            raise RuntimeError(f"[lrfix] optimizer LRs {got} != scheduler LRs {want} at step {state.global_step}")
        if not self._reported and state.is_world_process_zero:
            print(f"[lrfix] step {state.global_step}: optimizer LRs follow the scheduler {got}")
            self._reported = True


class DeterministicGroupedTrainer(Trainer):
    """Trainer with deterministic length-grouped sampling for reproducible resume.

    Default LengthGroupedSampler uses global torch RNG (non-deterministic across runs).
    This class replaces it with:
      - Distributed: DistributedLengthGroupedSampler (uses seed + epoch, fully deterministic)
      - Single-GPU: LengthGroupedSampler with explicit seeded Generator

    Also supports per-dataset loss logging from FlowMatchingWithExpert.
    Stage 3b: separate VLM / action-expert optimizer groups (different lr & weight_decay).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # FlowMatchingWithExpert.forward accepts **batch, which makes
        # Transformers 5 assume it consumes num_items_in_batch. Our custom
        # compute_loss does not, so leaving this True skips Trainer's GAS
        # normalization while also telling DeepSpeed scale_wrt_gas=False.
        # The result is both a 2x logged loss and 2x gradients for accum=2.
        self.model_accepts_loss_kwargs = False

    def _save_optimizer_and_scheduler(self, output_dir):
        """Keep DeepSpeed state, but serialize the custom scheduler without pickle."""

        super()._save_optimizer_and_scheduler(output_dir)
        legacy_scheduler = os.path.join(output_dir, "scheduler.pt")
        if self.args.should_save and os.path.isfile(legacy_scheduler):
            scheduler_json = os.path.join(output_dir, "scheduler_state.json")
            _atomic_json_dump(
                _json_safe_state(self.lr_scheduler.state_dict()),
                scheduler_json,
            )
            os.unlink(legacy_scheduler)

    def _load_optimizer_and_scheduler(self, checkpoint):
        if not self.is_deepspeed_enabled:
            return super()._load_optimizer_and_scheduler(checkpoint)
        if checkpoint is None:
            return

        # DeepSpeed already restored model and optimizer before this hook.
        # Transformers 5 manually restores a custom scheduler, but its .pt
        # loader refuses torch<2.6. Prefer our non-pickle sidecar.
        scheduler_json = os.path.join(checkpoint, "scheduler_state.json")
        legacy_scheduler = os.path.join(checkpoint, "scheduler.pt")
        if os.path.isfile(scheduler_json):
            with open(scheduler_json) as handle:
                self.lr_scheduler.load_state_dict(json.load(handle))
        elif os.path.isfile(legacy_scheduler):
            self.lr_scheduler.load_state_dict(
                _load_trusted_legacy_torch_state(legacy_scheduler)
            )
        else:
            return
        # DeepSpeed may restore base/peak LRs from its optimizer shards. The
        # separate LambdaLR sidecar must also control the very first resumed
        # update, not only updates after scheduler.step() has run once.
        restored_lrs = _spavla_lrfix_after_scheduler_load(self)
        global_rank0_print(f"[resume] restored optimizer LRs from scheduler: {restored_lrs}")

    def _save_rng_state(self, output_dir):
        """Serialize Python/NumPy/Torch RNG state as JSON + safetensors."""

        from safetensors.torch import save_file

        os.makedirs(output_dir, exist_ok=True)
        suffix = "" if self.args.world_size <= 1 else f"_{self.args.process_index}"
        metadata_path = os.path.join(output_dir, f"rng_state{suffix}.json")
        tensor_path = os.path.join(output_dir, f"rng_state{suffix}.safetensors")

        python_state = random.getstate()
        numpy_state = np.random.get_state()
        metadata = {
            "format_version": 1,
            "python_version": python_state[0],
            "python_internal": list(python_state[1]),
            "python_gauss": python_state[2],
            "numpy_bit_generator": numpy_state[0],
            "numpy_pos": numpy_state[2],
            "numpy_has_gauss": numpy_state[3],
            "numpy_cached_gaussian": numpy_state[4],
        }
        tensors = {
            "cpu": torch.random.get_rng_state().cpu().contiguous(),
            "numpy_keys": torch.from_numpy(
                numpy_state[1].astype(np.int64, copy=True)
            ).contiguous(),
        }
        if torch.cuda.is_available():
            cuda_states = (
                torch.cuda.random.get_rng_state_all()
                if self.args.world_size > 1
                else [torch.cuda.random.get_rng_state()]
            )
            metadata["cuda_count"] = len(cuda_states)
            for index, state_tensor in enumerate(cuda_states):
                tensors[f"cuda_{index}"] = state_tensor.cpu().contiguous()
        else:
            metadata["cuda_count"] = 0

        tensor_temporary = f"{tensor_path}.tmp-{os.getpid()}"
        save_file(tensors, tensor_temporary)
        os.chmod(tensor_temporary, 0o600)
        os.replace(tensor_temporary, tensor_path)
        _atomic_json_dump(metadata, metadata_path)

    def _load_rng_state(self, checkpoint):
        if checkpoint is None:
            return

        from safetensors.torch import load_file

        suffix = "" if self.args.world_size <= 1 else f"_{self.args.process_index}"
        metadata_path = os.path.join(checkpoint, f"rng_state{suffix}.json")
        tensor_path = os.path.join(checkpoint, f"rng_state{suffix}.safetensors")
        if os.path.isfile(metadata_path) and os.path.isfile(tensor_path):
            with open(metadata_path) as handle:
                metadata = json.load(handle)
            tensors = load_file(tensor_path, device="cpu")
            python_state = (
                int(metadata["python_version"]),
                tuple(metadata["python_internal"]),
                metadata["python_gauss"],
            )
            numpy_state = (
                metadata["numpy_bit_generator"],
                tensors["numpy_keys"].numpy().astype(np.uint32),
                int(metadata["numpy_pos"]),
                int(metadata["numpy_has_gauss"]),
                float(metadata["numpy_cached_gaussian"]),
            )
            checkpoint_rng_state = {
                "python": python_state,
                "numpy": numpy_state,
                "cpu": tensors["cpu"],
            }
            cuda_count = int(metadata.get("cuda_count", 0))
            if cuda_count:
                checkpoint_rng_state["cuda"] = [
                    tensors[f"cuda_{index}"] for index in range(cuda_count)
                ]
        else:
            legacy_path = os.path.join(checkpoint, f"rng_state{suffix}.pth")
            if not os.path.isfile(legacy_path):
                global_rank0_print(
                    f"[resume] RNG state not found for process {self.args.process_index}; "
                    "resume remains functional but is not bitwise reproducible."
                )
                return
            checkpoint_rng_state = _load_trusted_legacy_torch_state(legacy_path)

        random.setstate(checkpoint_rng_state["python"])
        np.random.set_state(checkpoint_rng_state["numpy"])
        torch.random.set_rng_state(checkpoint_rng_state["cpu"])
        if torch.cuda.is_available() and "cuda" in checkpoint_rng_state:
            if self.args.world_size > 1:
                torch.cuda.random.set_rng_state_all(checkpoint_rng_state["cuda"])
            else:
                torch.cuda.random.set_rng_state(checkpoint_rng_state["cuda"][0])

    def create_scheduler(self, num_training_steps, optimizer=None):
        decay_start = os.environ.get("SPAVLA_LR_DECAY_START")
        if not decay_start:
            return super().create_scheduler(num_training_steps, optimizer)
        if self.lr_scheduler is None:
            from torch.optim.lr_scheduler import LambdaLR

            start = int(decay_start)
            if not self.args.resume_from_checkpoint or not 0 < start < num_training_steps:
                raise ValueError(f"SPAVLA_LR_DECAY_START={start} needs a resumed run with max_steps > start")
            self.lr_scheduler = LambdaLR(
                optimizer if optimizer is not None else self.optimizer,
                _spavla_decay_lambda(start, num_training_steps),
            )
            self._created_lr_scheduler = True
            global_rank0_print(
                f"[lrfix] WSD decay: constant peak LR until step {start}, cosine to 0 at step {num_training_steps}"
            )
        return self.lr_scheduler

    def create_optimizer(self):
        """Split language, vision/connectors, and action optimizer groups."""
        if self.optimizer is not None:
            # Transformers 5 + DeepSpeed calls this twice (deepspeed_init, then create_optimizer_and_scheduler).
            # Rebuilding here left the LR scheduler bound to an orphan optimizer (2026-09-24 fix).
            return self.optimizer
        from qwenvl.model.action_expert import FlowMatchingWithExpert
        model = self.model

        llm_scale, vision_scale = _effective_stage3_lr_scales(self.args)

        # Only apply custom groups for Stage 3 co-training
        if not isinstance(model, FlowMatchingWithExpert) or (
            llm_scale == 1.0 and vision_scale == 1.0
        ):
            return super().create_optimizer()

        llm_lr = self.args.learning_rate * llm_scale
        vision_lr = self.args.learning_rate * vision_scale
        vlm_wd = self.args.vlm_weight_decay

        # Use the same robust LayerNorm/RMSNorm/bias filtering as upstream
        # Transformers. Substring matching missed several custom norm classes.
        llm_decay, llm_no_decay = [], []
        vision_decay, vision_no_decay = [], []
        action_decay, action_no_decay = [], []
        decay_parameter_names = set(self.get_decay_parameter_names(model))

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_no_decay = name not in decay_parameter_names
            parameter_group = _stage3_parameter_lr_group(name)
            grouped_parameters = {
                "llm": (llm_decay, llm_no_decay),
                "vision": (vision_decay, vision_no_decay),
                "action": (action_decay, action_no_decay),
            }
            decay_group, no_decay_group = grouped_parameters[parameter_group]
            (no_decay_group if is_no_decay else decay_group).append(param)

        # spavla_group is read only for unambiguous LR logging.
        optimizer_grouped_parameters = [
            {"params": llm_decay, "lr": llm_lr, "weight_decay": vlm_wd,
             "spavla_group": "llm"},
            {"params": llm_no_decay, "lr": llm_lr, "weight_decay": 0.0,
             "spavla_group": "llm"},
            {"params": vision_decay, "lr": vision_lr, "weight_decay": vlm_wd,
             "spavla_group": "vision"},
            {"params": vision_no_decay, "lr": vision_lr, "weight_decay": 0.0,
             "spavla_group": "vision"},
            {"params": action_decay, "lr": self.args.learning_rate,
             "weight_decay": self.args.weight_decay, "spavla_group": "action"},
            {"params": action_no_decay, "lr": self.args.learning_rate,
             "weight_decay": 0.0, "spavla_group": "action"},
        ]
        # Remove empty groups
        optimizer_grouped_parameters = [g for g in optimizer_grouped_parameters if g["params"]]

        # Every trainable parameter must occur in exactly one optimizer group.
        # This catches small parameters (for example scene layer_logits) being
        # silently omitted by future grouping changes.
        expected_parameter_ids = {
            id(parameter): name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        grouped_parameter_ids = [
            id(parameter)
            for group in optimizer_grouped_parameters
            for parameter in group["params"]
        ]
        duplicate_parameter_ids = {
            parameter_id
            for parameter_id in grouped_parameter_ids
            if grouped_parameter_ids.count(parameter_id) > 1
        }
        missing_parameter_ids = set(expected_parameter_ids).difference(
            grouped_parameter_ids
        )
        unexpected_parameter_ids = set(grouped_parameter_ids).difference(
            expected_parameter_ids
        )
        if duplicate_parameter_ids or missing_parameter_ids or unexpected_parameter_ids:
            missing_names = [
                expected_parameter_ids[parameter_id]
                for parameter_id in sorted(missing_parameter_ids)
            ]
            raise RuntimeError(
                "Optimizer parameter coverage is invalid: "
                f"missing={missing_names[:20]} "
                f"duplicates={len(duplicate_parameter_ids)} "
                f"unexpected={len(unexpected_parameter_ids)}"
            )

        n_llm = sum(p.numel() for p in llm_decay + llm_no_decay)
        n_vision = sum(p.numel() for p in vision_decay + vision_no_decay)
        n_action = sum(p.numel() for p in action_decay + action_no_decay)
        global_rank0_print(
            f"[create_optimizer] LLM params: {n_llm:,} "
            f"(lr={llm_lr}, wd={vlm_wd}), Vision params: {n_vision:,} "
            f"(lr={vision_lr}, wd={vlm_wd}), Action params: {n_action:,} "
            f"(lr={self.args.learning_rate}, wd={self.args.weight_decay}); "
            f"coverage={len(grouped_parameter_ids)}/{len(expected_parameter_ids)}"
        )

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
        # Remove lr from kwargs since we set it per-group
        optimizer_kwargs.pop("lr", None)
        self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        if isinstance(outputs, dict):
            loss = outputs["loss"]
            # Accumulate detached device scalars without .item(). Calling
            # self.log() here used to force ~13 GPU synchronizations on every
            # microbatch and produced a 63 MB trainer_state.json at 24k steps.
            if model.training:
                if not hasattr(self, "_sub_loss_sums"):
                    self._sub_loss_sums = {}
                    self._sub_loss_counts = {}
                for k, v in outputs.items():
                    if k == "loss":
                        continue
                    if isinstance(v, torch.Tensor) and v.ndim == 0:
                        value = v.detach().float()
                        if k in self._sub_loss_sums:
                            self._sub_loss_sums[k].add_(value)
                            self._sub_loss_counts[k] += 1
                        else:
                            self._sub_loss_sums[k] = value.clone()
                            self._sub_loss_counts[k] = 1
        else:
            loss = outputs
        return (loss, outputs) if return_outputs else loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """Attach globally reduced sub-losses at Trainer's logging boundary."""

        # Trainer logs only its first param group by default. Surface each
        # semantic group explicitly so split LLM/vision schedules are visible.
        if "learning_rate" in logs and self.optimizer is not None:
            grouped_lrs = {"llm": [], "vision": [], "action": []}
            for group in self.optimizer.param_groups:
                group_name = group.get("spavla_group")
                if group_name in grouped_lrs:
                    grouped_lrs[group_name].append(float(group["lr"]))
            if any(grouped_lrs.values()):
                logs = dict(logs)
                effective_lrs = {
                    name: min(values)
                    for name, values in grouped_lrs.items()
                    if values
                }
                for name, value in effective_lrs.items():
                    log_name = "action_expert" if name == "action" else name
                    logs[f"learning_rate/{log_name}"] = value
                if "llm" in effective_lrs and "vision" in effective_lrs:
                    if effective_lrs["llm"] == effective_lrs["vision"]:
                        logs["learning_rate/vlm"] = effective_lrs["llm"]
                if "action" in effective_lrs:
                    for target_name in ("llm", "vision"):
                        if target_name in effective_lrs:
                            logs[
                                f"learning_rate/action_over_{target_name}"
                            ] = effective_lrs["action"] / max(
                                effective_lrs[target_name], 1e-30
                            )

        pending_sums = getattr(self, "_sub_loss_sums", None)
        if "loss" in logs and pending_sums:
            try:
                device = next(self.model.parameters()).device
            except StopIteration:
                device = torch.device("cpu")
            logs = dict(logs)
            logs.update(
                distributed_metric_means(
                    pending_sums,
                    self._sub_loss_counts,
                    device=device,
                )
            )
            self._sub_loss_sums = {}
            self._sub_loss_counts = {}
        super().log(logs, start_time=start_time)

    def prediction_step(
        self, model, inputs, prediction_loss_only, ignore_keys=None
    ):
        """Loss-only eval with the flow randomness pinned.

        Two things would otherwise make the held-out number unusable.  The model
        returns a dict of scalar sub-losses rather than logits, which the default
        loop would try to gather and concatenate as predictions.  And
        compute_flow_loss draws a fresh (noise, t) per call, so the same weights
        would score differently on every evaluation; that variance is comparable
        to the real per-epoch progress, which is exactly the signal the held-out
        set exists to show.  Seed from the eval batch counter so each batch gets
        its own draw and evaluation N and N+1 score the same rows with the same
        draw.  Ranks share the counter but hold different rows, so they draw the
        same noise for different samples; that is harmless, since what has to be
        reproducible is the comparison between evaluations, not across ranks.

        All ranks must run the same number of eval batches, because the flow and
        LM reductions all_reduce their valid-target counts.  DistributedSampler
        guarantees that by padding every rank to the same length.
        """
        inputs = self._prepare_inputs(inputs)
        counter = getattr(self, "_eval_batch_counter", 0)
        self._eval_batch_counter = counter + 1

        seed = int(self.args.seed) + 1_000_003 * counter
        cpu_state = torch.random.get_rng_state()
        cuda_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        try:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                outputs = model(**inputs)
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            loss = loss.mean().detach()
        finally:
            torch.random.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

        # Sub-losses are scalars, not per-sample predictions; returning them as
        # logits would make the gather step meaningless.
        return (loss, None, None)

    def evaluate(self, *args, **kwargs):
        # Restart the per-batch seeding so evaluation N and N+1 score the same
        # rows with the same noise, making their difference attributable to the
        # weights alone.
        self._eval_batch_counter = 0
        return super().evaluate(*args, **kwargs)

    def _get_eval_sampler(self, eval_dataset):
        """Evaluate in a fixed order, ignoring group_by_length.

        Trainer would otherwise build a LengthGroupedSampler for eval too, and
        with no length column it infers lengths by materializing every row --
        decoding the whole held-out set just to measure it, before evaluating it.
        Grouping buys nothing here anyway: there is no backward pass, so a padded
        batch costs a padded forward and nothing more.  A fixed order also keeps
        successive evaluations comparable row-for-row.

        Note that DistributedSampler pads a short final batch by repeating rows,
        and Trainer averages eval_loss over the padded stream, so a held-out size
        that is not a multiple of world_size * per_device_eval_batch_size makes a
        few rows count twice.  That bias is constant across evaluations, so
        deltas stay valid, but size the split to divide exactly (the shipped
        held-out set is 1040 = 80 * 13) to keep the absolute number honest.
        """
        if eval_dataset is None or not has_length(eval_dataset):
            return None
        if self.args.world_size <= 1:
            return torch.utils.data.SequentialSampler(eval_dataset)
        return torch.utils.data.DistributedSampler(
            eval_dataset,
            num_replicas=self.args.world_size,
            rank=self.args.process_index,
            shuffle=False,
        )

    def _get_train_sampler(self, train_dataset=None):
        train_dataset = train_dataset if train_dataset is not None else self.train_dataset
        if train_dataset is None or not has_length(train_dataset):
            return None

        from qwenvl.data.lerobot.spatial_dataset import spatial_routing_datasets
        has_spatial_routes = next(spatial_routing_datasets(train_dataset), None) is not None

        mixture_groups = getattr(
            train_dataset, "mixture_sampling_groups", None
        )
        if not self.args.group_by_length:
            if has_spatial_routes:
                raise ValueError("spatial_instruction requires group_by_length=True for epoch-aware QA routing")
            if mixture_groups:
                raise ValueError(
                    "dataset-level sampling weights require group_by_length=True "
                    "so SpaVLABalancedSampler owns the global distributed order"
                )
            return super()._get_train_sampler(train_dataset)

        lengths = None
        if _has_datasets and isinstance(train_dataset, _datasets_lib.Dataset):
            length_col = getattr(self.args, "length_column_name", "length")
            if length_col in train_dataset.column_names:
                lengths = train_dataset[length_col]
        # Fall back to dataset.lengths property (e.g. LeRobotSpaVLADataset)
        if lengths is None and hasattr(train_dataset, 'lengths'):
            lengths = train_dataset.lengths

        model_input_name = None
        if self.processing_class is not None:
            model_input_name = self.processing_class.model_input_names[0]

        seed = self.args.data_seed if self.args.data_seed is not None else self.args.seed

        if self.args.world_size > 1 or mixture_groups or has_spatial_routes:
            image_counts = getattr(train_dataset, "image_counts", None)
            if image_counts is not None:
                # Prefer cost-balanced grouping when the dataset can report
                # images per sample.  DistributedLengthGroupedSampler sizes its
                # megabatch by the per-device batch and then strides by rank,
                # which both loses the grouping and, once fixed, concentrates
                # every multi-image row on one rank.  See SpaVLABalancedSampler.
                global_batch = (
                    self.args.per_device_train_batch_size
                    * self.args.gradient_accumulation_steps
                    * self.args.world_size
                )
                has_exact_visual_costs = bool(
                    getattr(train_dataset, "has_exact_visual_costs", False)
                )
                cost_window_steps = int(
                    getattr(self.args, "sampler_cost_window_steps", 1)
                )
                if cost_window_steps > 1 and not has_exact_visual_costs:
                    raise ValueError(
                        "sampler_cost_window_steps > 1 requires exact per-sample "
                        "VGGT visual-cost metadata for every concatenated source"
                    )
                sampler = SpaVLABalancedSampler(
                    train_dataset,
                    global_batch_size=global_batch,
                    image_counts=image_counts,
                    token_counts=lengths,
                    action_counts=(
                        getattr(train_dataset, "action_counts", None)
                        if bool(
                            getattr(
                                self.model,
                                "_spavla_compact_action_batch",
                                False,
                            )
                        )
                        else None
                    ),
                    vggt_max_grid_heights=(
                        getattr(train_dataset, "vggt_max_grid_heights")
                        if has_exact_visual_costs
                        else None
                    ),
                    vggt_grid_height_sums=(
                        getattr(train_dataset, "vggt_grid_height_sums")
                        if has_exact_visual_costs
                        else None
                    ),
                    cost_window_steps=cost_window_steps,
                    materialize_batches=(
                        int(self.args.max_steps)
                        if int(getattr(self.args, "max_steps", -1)) > 0
                        else None
                    ),
                    align_declared_exposures=bool(
                        getattr(
                            self.args,
                            "sampler_align_declared_exposures",
                            False,
                        )
                    ),
                    mixture_groups=mixture_groups,
                    num_replicas=self.args.world_size,
                    rank=self.args.process_index,
                    seed=seed,
                )
                if self.args.process_index == 0:
                    global_rank0_print(
                        "[sampler] SpaVLABalancedSampler: global_batch="
                        f"{global_batch}, per_rank={sampler.per_replica_batch_size}, "
                        f"balance={sampler.describe_balance()}, "
                        f"mixture={sampler.describe_mixture()}"
                    )
                return sampler
            # Falling back here is safe only while every row costs the same.
            # Once a multi-image set is co-trained, a dataset that cannot report
            # image_counts means the packing is off and one rank carries the
            # 8-image rows, so make that a startup failure rather than a silent
            # 10% idle tax nobody notices.
            spread = None
            if lengths is not None and len(set(lengths)) > 1:
                spread = max(lengths) / max(min(lengths), 1)
            if spread is not None and spread >= 2:
                raise ValueError(
                    "group_by_length is on and per-sample cost varies by "
                    f"{spread:.1f}x, but the dataset does not expose "
                    "image_counts, so SpaVLABalancedSampler cannot balance the "
                    "ranks. Expose image_counts (see CostAwareConcatDataset) "
                    "instead of falling back to length grouping, which strides "
                    "by rank and concentrates the expensive rows."
                )
            return DistributedLengthGroupedSampler(
                self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps,
                dataset=train_dataset,
                num_replicas=self.args.world_size,
                rank=self.args.process_index,
                seed=seed,
                drop_last=self.args.dataloader_drop_last,
                lengths=lengths,
                model_input_name=model_input_name,
            )

        g = torch.Generator()
        g.manual_seed(seed)
        return LengthGroupedSampler(
            self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps,
            dataset=train_dataset,
            lengths=lengths,
            model_input_name=model_input_name,
            generator=g,
        )

    def get_train_dataloader(self):
        """Override to use DistributedLengthGroupedSampler directly,
        bypassing accelerator.prepare() which would replace our length-grouped sampler
        with a plain DistributedSampler (losing the grouping).

        We create a thin wrapper that forwards set_epoch() to the sampler so that
        Trainer's epoch-based shuffling still works correctly.
        """
        if not self.args.group_by_length:
            # Deliberately not super(): qwenvl.train.trainer monkeypatches
            # Trainer.get_train_dataloader, and that patch engages on
            # hasattr(dataset, "image_counts") -- which the LeRobot adapter now
            # exposes for the balanced sampler.  The patch attaches no
            # set_epoch, so DistributedLengthGroupedSampler would reseed with
            # seed + 0 on every epoch and replay one frozen order for the whole
            # run.
            #
            # Resolve the pre-patch function from the same module object that
            # this file already imported as bare `trainer` (line 41).  trainer.py
            # is reachable under two names -- `trainer` and `qwenvl.train.trainer`
            # -- so Python treats it as two modules and applies the patch twice;
            # the second module's `_original_get_train_dataloader` is the *first*
            # module's patch, not the real original.
            return _trainer_module._original_get_train_dataloader(self)

        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self._get_collator_with_removed_columns(self.data_collator, description="Training")

        sampler = self._get_train_sampler(train_dataset)

        dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            sampler=sampler,
            collate_fn=data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            drop_last=self.args.dataloader_drop_last,
            prefetch_factor=self.args.dataloader_prefetch_factor,
            persistent_workers=(
                self.args.dataloader_persistent_workers
                if self.args.dataloader_num_workers > 0
                else False
            ),
        )
        # Attach set_epoch so Trainer can update sampler seed each epoch
        if hasattr(sampler, 'set_epoch'):
            dataloader.set_epoch = sampler.set_epoch
        return dataloader


local_rank = None


def rank0_print(*args):
    global_rank0_print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk.
    Non-PEFT trainable params (ViT LoRA, vggt_ca, etc.) are saved automatically
    by the monkey-patched Trainer.save_model in trainer.py."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


# ── Token replacement: tool tokens → task tokens (same IDs) ──
TOKEN_REPLACEMENTS = {
    "<tool_call>": "<action>",
    "</tool_call>": "</action>",
    "<tool_response>": "<answer>",
    "</tool_response>": "</answer>",
}


def _replace_special_tokens(tok):
    """Replace tool tokens with task-specific tokens by swapping vocab entries.
    Data should use <action>/<answer>, which get mapped to the same IDs as
    <tool_call>/<tool_response> so embeddings are reused without resizing."""
    import json, tempfile, os, shutil

    # Save tokenizer to temp dir
    tmpdir = tempfile.mkdtemp()
    tok.save_pretrained(tmpdir)

    # Modify tokenizer.json: replace token strings
    tok_json_path = os.path.join(tmpdir, "tokenizer.json")
    if os.path.exists(tok_json_path):
        with open(tok_json_path, "r") as f:
            content = f.read()
        for old, new in TOKEN_REPLACEMENTS.items():
            content = content.replace(old, new)
        with open(tok_json_path, "w") as f:
            f.write(content)

    # Also modify tokenizer_config.json
    config_path = os.path.join(tmpdir, "tokenizer_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            content = f.read()
        for old, new in TOKEN_REPLACEMENTS.items():
            content = content.replace(old, new)
        with open(config_path, "w") as f:
            f.write(content)

    # Reload from modified files
    new_tok = type(tok).from_pretrained(tmpdir)
    shutil.rmtree(tmpdir)

    # Copy state back into original tokenizer
    tok.__dict__.update(new_tok.__dict__)
    return tok


def _ckpt_has_key_prefix(model_path: str, prefix: str) -> bool:
    """Check if the checkpoint at model_path contains any key starting with prefix.
    Also checks for 'vlm.' + prefix (FlowMatchingWithExpert wraps VLM with vlm.* prefix)."""
    import os, json, glob
    prefixes = [prefix, f"vlm.{prefix}", f"vlm.base_model.model.{prefix}"]

    def _any_match(keys):
        return any(k.startswith(p) for k in keys for p in prefixes)

    # Try safetensors index first
    index_file = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file) as f:
            weight_map = json.load(f).get("weight_map", {})
        return _any_match(weight_map)
    # Try single safetensors
    if os.path.exists(os.path.join(model_path, "model.safetensors")):
        from safetensors import safe_open
        with safe_open(os.path.join(model_path, "model.safetensors"), framework="pt") as f:
            return _any_match(f.keys())
    # Try pytorch bin index
    index_file = os.path.join(model_path, "pytorch_model.bin.index.json")
    if os.path.exists(index_file):
        with open(index_file) as f:
            weight_map = json.load(f).get("weight_map", {})
        return _any_match(weight_map)
    return False


def _ckpt_has_vit_lora(model_path: str | None) -> bool:
    """Return whether a Stage-3 checkpoint contains custom QwenViT LoRA.

    Text adapters use PEFT's ``lora_A.default.weight`` keys. The QwenViT
    adapters are deliberately kept outside PEFT so the historical text-only
    Bridge checkpoint can be loaded without changing its representation; their
    state keys end in ``lora_A``/``lora_B`` below ``visual.blocks``.
    """
    if not model_path:
        return False
    import glob
    import json
    import os

    def _matches(key: str) -> bool:
        return (
            ".visual.blocks." in key
            and (key.endswith(".lora_A") or key.endswith(".lora_B"))
        )

    index_file = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file) as handle:
            return any(
                _matches(key)
                for key in json.load(handle).get("weight_map", {})
            )
    for filename in sorted(glob.glob(os.path.join(model_path, "model*.safetensors"))):
        from safetensors import safe_open

        with safe_open(filename, framework="pt") as handle:
            if any(_matches(key) for key in handle.keys()):
                return True
    return False


def _ckpt_has_text_lora(model_path: str | None) -> bool:
    """Return whether a Stage-3 checkpoint contains PEFT text adapters."""
    if not model_path:
        return False
    import glob
    import json
    import os

    def _matches(key: str) -> bool:
        return (
            ".language_model.layers." in key
            and (
                ".lora_A." in key
                or ".lora_B." in key
            )
            and key.endswith(".weight")
        )

    index_file = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_file):
        with open(index_file) as handle:
            return any(
                _matches(key)
                for key in json.load(handle).get("weight_map", {})
            )
    for filename in sorted(glob.glob(os.path.join(model_path, "model*.safetensors"))):
        from safetensors import safe_open

        with safe_open(filename, framework="pt") as handle:
            if any(_matches(key) for key in handle.keys()):
                return True
    return False


_TEXT_LORA_PROJECTION_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj")


def _canonical_text_lora_module_name(name: str) -> str:
    """Map PEFT and plain-Qwen module names to the same stable name."""

    marker = "model.language_model.layers."
    marker_index = name.find(marker)
    if marker_index < 0:
        raise ValueError(f"Not a Qwen text-transformer module: {name}")
    return name[marker_index:]


def _text_lora_probe_coordinates(module, probes_per_module: int) -> list[tuple[int, int]]:
    """Choose deterministic, high-signal coordinates in one low-rank update."""

    adapter_names = list(module.lora_A.keys())
    if len(adapter_names) != 1:
        raise RuntimeError(
            "Text-LoRA merge verification requires exactly one adapter per "
            f"projection, found {adapter_names}"
        )
    adapter_name = adapter_names[0]
    weight_a = module.lora_A[adapter_name].weight.detach()
    weight_b = module.lora_B[adapter_name].weight.detach()
    if bool(getattr(module, "fan_in_fan_out", False)):
        raise RuntimeError(
            "Text-LoRA merge verification does not accept fan_in_fan_out=True"
        )

    # Pair high-norm B rows with high-norm A columns so the probes are likely
    # to survive bf16 rounding. Add fixed edge/centre coordinates to avoid a
    # validation that depends only on norm ranking.
    top_count = max(1, min(4, probes_per_module, weight_b.shape[0], weight_a.shape[1]))
    row_norms = torch.linalg.vector_norm(weight_b.float(), dim=1)
    col_norms = torch.linalg.vector_norm(weight_a.float(), dim=0)
    top_rows = torch.topk(row_norms, k=top_count, sorted=True).indices.tolist()
    top_cols = torch.topk(col_norms, k=top_count, sorted=True).indices.tolist()
    candidates = [
        (row, col)
        for row in top_rows
        for col in top_cols
    ]
    candidates.extend(
        [
            (0, 0),
            (weight_b.shape[0] - 1, weight_a.shape[1] - 1),
            (weight_b.shape[0] // 2, weight_a.shape[1] // 2),
            (weight_b.shape[0] // 3, (2 * weight_a.shape[1]) // 3),
        ]
    )
    unique = []
    seen = set()
    for coordinate in candidates:
        if coordinate not in seen:
            unique.append(coordinate)
            seen.add(coordinate)
        if len(unique) == probes_per_module:
            break
    return unique


def _snapshot_text_lora_merge_probes(
    peft_model,
    *,
    expected_modules: int,
    probes_per_module: int = 8,
) -> dict:
    """Snapshot numerical expectations before merging a loaded text LoRA.

    The snapshot is intentionally sparse: retaining every dense ``B @ A``
    update for Qwen would require several additional GB. Every q/k/v/o
    projection is nevertheless covered, using deterministic high-signal
    coordinates and the exact dtype/rounding order used by PEFT on CPU.
    """

    if probes_per_module < 1:
        raise ValueError("probes_per_module must be positive")

    records = []
    adapter_names_seen = set()
    for module_name, module in peft_model.named_modules():
        if "model.language_model.layers." not in module_name:
            continue
        if not module_name.endswith(_TEXT_LORA_PROJECTION_NAMES):
            continue
        if not all(hasattr(module, field) for field in ("lora_A", "lora_B", "scaling")):
            continue

        adapter_names = list(module.lora_A.keys())
        if len(adapter_names) != 1:
            raise RuntimeError(
                "Text-LoRA merge verification requires exactly one adapter; "
                f"{module_name} has {adapter_names}"
            )
        adapter_name = adapter_names[0]
        adapter_names_seen.add(adapter_name)
        if adapter_name in getattr(module, "lora_variant", {}):
            raise RuntimeError(
                "Text-LoRA merge verification currently supports vanilla LoRA "
                f"only, but {module_name} uses a variant"
            )
        if bool(getattr(module, "lora_bias", {}).get(adapter_name, False)):
            raise RuntimeError(
                "Text-LoRA merge verification requires lora_bias=False: "
                f"{module_name}"
            )

        base_layer = (
            module.get_base_layer()
            if hasattr(module, "get_base_layer")
            else module.base_layer
        )
        base_weight = base_layer.weight.detach()
        weight_a = module.lora_A[adapter_name].weight.detach()
        weight_b = module.lora_B[adapter_name].weight.detach()
        if not torch.isfinite(weight_a).all() or not torch.isfinite(weight_b).all():
            raise RuntimeError(
                f"Non-finite text-LoRA parameters before merge: {module_name}"
            )
        if float(weight_a.float().norm()) == 0.0 or float(weight_b.float().norm()) == 0.0:
            raise RuntimeError(
                f"Zero-norm text-LoRA matrix before merge: {module_name}"
            )

        scale = float(module.scaling[adapter_name])
        coordinates = _text_lora_probe_coordinates(module, probes_per_module)
        module_probes = []
        for row, col in coordinates:
            # PEFT casts CPU fp16/bf16 LoRA matrices to fp32 for B@A, then
            # casts the delta back before adding it to the base weight.
            cast_to_fp32 = (
                weight_b.device.type == "cpu"
                and weight_b.dtype in (torch.float16, torch.bfloat16)
            )
            row_values = weight_b[row]
            col_values = weight_a[:, col]
            if cast_to_fp32:
                row_values = row_values.float()
                col_values = col_values.float()
            delta = torch.matmul(row_values, col_values) * scale
            delta = delta.to(dtype=base_weight.dtype)
            original = base_weight[row, col].detach().clone()
            expected = (original + delta).to(dtype=base_weight.dtype)
            module_probes.append(
                {
                    "row": int(row),
                    "col": int(col),
                    "original": float(original.float().cpu()),
                    "expected": float(expected.float().cpu()),
                    "delta_before_rounding": float(delta.float().cpu()),
                }
            )

        records.append(
            {
                "name": _canonical_text_lora_module_name(module_name),
                "dtype": str(base_weight.dtype).replace("torch.", ""),
                "probes": module_probes,
            }
        )

    if len(records) != int(expected_modules):
        raise RuntimeError(
            "Text-LoRA merge probe coverage mismatch: "
            f"expected {expected_modules}, found {len(records)}"
        )
    if len(adapter_names_seen) != 1:
        raise RuntimeError(
            "Text-LoRA projections do not share one adapter name: "
            f"{sorted(adapter_names_seen)}"
        )
    return {
        "method": "all_projection_sparse_weight_identity_v1",
        "adapter_name": next(iter(adapter_names_seen)),
        "modules": records,
    }


def _verify_text_lora_merge_probes(
    merged_model,
    snapshot: dict,
    *,
    expected_modules: int,
) -> dict:
    """Fail closed unless every pre-merge probe matches the merged weights."""

    merged_modules = {}
    for module_name, module in merged_model.named_modules():
        if "model.language_model.layers." not in module_name:
            continue
        if module_name.endswith(_TEXT_LORA_PROJECTION_NAMES):
            merged_modules[_canonical_text_lora_module_name(module_name)] = module

    records = list(snapshot.get("modules", []))
    if len(records) != int(expected_modules):
        raise RuntimeError(
            "Text-LoRA merge snapshot coverage changed unexpectedly: "
            f"expected {expected_modules}, found {len(records)}"
        )

    maximum_absolute_error = 0.0
    changed_probes = 0
    checked_probes = 0
    mismatches = []
    for record in records:
        module_name = record["name"]
        module = merged_modules.get(module_name)
        if module is None or not hasattr(module, "weight"):
            raise RuntimeError(
                f"Merged text projection is missing: {module_name}"
            )
        weight = module.weight.detach()
        if "lora_" in type(module).__name__.lower() or hasattr(module, "lora_A"):
            raise RuntimeError(
                f"Merged text projection still exposes LoRA state: {module_name}"
            )
        for probe in record["probes"]:
            actual_tensor = weight[probe["row"], probe["col"]]
            actual = float(actual_tensor.float().cpu())
            expected = float(probe["expected"])
            original = float(probe["original"])
            absolute_error = abs(actual - expected)
            maximum_absolute_error = max(maximum_absolute_error, absolute_error)
            checked_probes += 1
            if actual != original:
                changed_probes += 1

            # Both expected and actual are already quantized to the model's
            # weight dtype. Equality is therefore the strongest useful test;
            # permit one representable step for backend GEMM accumulation
            # differences between a scalar probe and PEFT's full B@A.
            expected_tensor = torch.tensor(
                expected,
                dtype=actual_tensor.dtype,
                device=actual_tensor.device,
            )
            next_up = torch.nextafter(
                expected_tensor,
                torch.tensor(float("inf"), dtype=actual_tensor.dtype, device=actual_tensor.device),
            )
            next_down = torch.nextafter(
                expected_tensor,
                torch.tensor(float("-inf"), dtype=actual_tensor.dtype, device=actual_tensor.device),
            )
            one_ulp = max(
                abs(float((next_up - expected_tensor).float().cpu())),
                abs(float((expected_tensor - next_down).float().cpu())),
                torch.finfo(actual_tensor.dtype).tiny,
            )
            if not torch.isfinite(actual_tensor) or absolute_error > one_ulp:
                mismatches.append(
                    {
                        "module": module_name,
                        "row": probe["row"],
                        "col": probe["col"],
                        "actual": actual,
                        "expected": expected,
                        "absolute_error": absolute_error,
                        "one_ulp": one_ulp,
                    }
                )

    if mismatches:
        raise RuntimeError(
            "Text-LoRA merge numerical verification failed; first mismatches: "
            f"{mismatches[:4]}"
        )
    if changed_probes == 0:
        raise RuntimeError(
            "Text-LoRA merge probes all remained equal to the base weights; "
            "the adapter contribution was not observed"
        )

    return {
        "method": snapshot["method"],
        "adapter_name": snapshot["adapter_name"],
        "modules_checked": len(records),
        "probes_checked": checked_probes,
        "probes_changed_after_bf16_rounding": changed_probes,
        "max_absolute_error": maximum_absolute_error,
        "tolerance": "one_weight_dtype_ulp",
        "passed": True,
    }


def _checkpoint_action_contract(model_path: str | None) -> dict | None:
    """Read the optional Stage-3 training contract next to a checkpoint."""
    if not model_path:
        return None
    from pathlib import Path

    checkpoint = Path(model_path).expanduser().resolve()
    for candidate in (
        checkpoint / "run_manifest.json",
        checkpoint.parent / "run_manifest.json",
        checkpoint.parent.parent / "run_manifest.json",
    ):
        if not candidate.is_file():
            continue
        import json

        manifest = json.loads(candidate.read_text(encoding="utf-8"))
        action_contract = manifest.get("action_contract")
        return action_contract if isinstance(action_contract, dict) else None
    return None


def _checkpoint_vision_lora_contract(model_path: str | None) -> dict | None:
    """Read the optional vision-LoRA contract adjacent to a checkpoint."""
    action_contract = _checkpoint_action_contract(model_path)
    if action_contract is None:
        return None
    vision_lora = action_contract.get("vision_lora")
    return vision_lora if isinstance(vision_lora, dict) else None


def _checkpoint_text_lora_contract(model_path: str | None) -> dict | None:
    """Read the optional text-LoRA contract adjacent to a checkpoint."""
    action_contract = _checkpoint_action_contract(model_path)
    if action_contract is None:
        return None
    text_lora = action_contract.get("lora")
    return text_lora if isinstance(text_lora, dict) else None


def _resolve_text_lora_load_mode(
    *,
    has_stage3_parent: bool,
    parent_has_text_lora: bool,
    lora_enable: bool,
    merge_loaded_lora_for_full_llm: bool,
) -> str:
    """Choose when Stage-3 text LoRA modules must be constructed.

    PEFT replaces native projection keys such as ``q_proj.weight`` with
    ``q_proj.base_layer.weight``.  A native/full parent therefore has to be
    loaded before a fresh adapter is injected, whereas an adapter parent has
    to see the matching PEFT structure before its state dict is loaded.
    """

    if (
        parent_has_text_lora
        and not lora_enable
        and not merge_loaded_lora_for_full_llm
    ):
        raise ValueError(
            "Stage-3 checkpoint contains text LoRA but lora_enable=False"
        )
    if merge_loaded_lora_for_full_llm:
        return "before_parent" if parent_has_text_lora else "none"
    if not lora_enable:
        return "none"
    if has_stage3_parent and not parent_has_text_lora:
        return "after_parent"
    return "before_parent"


def _validate_requested_vit_lora_contract(model_args, contract: dict) -> None:
    expected = {
        "enabled": bool(model_args.tune_vit_lora),
        "layers": int(model_args.vit_lora_layers),
        "r": int(model_args.vit_lora_r),
        "alpha": int(model_args.vit_lora_alpha),
        "target_scope": str(model_args.vit_lora_target_scope),
    }
    actual = {
        "enabled": bool(contract.get("enabled", False)),
        "layers": int(contract.get("layers", 0)),
        "r": int(contract.get("r", 0)),
        "alpha": int(contract.get("alpha", 0)),
        "target_scope": str(contract.get("target_scope", "attention")),
    }
    if actual != expected:
        raise ValueError(
            "Requested QwenViT LoRA does not match checkpoint manifest: "
            f"requested={expected}, checkpoint={actual}"
        )


def _native_qwen_vit_modules(visual):
    """Yield native QwenViT modules, excluding mergers and all VGGT paths."""
    for name in ("patch_embed", "pos_embed", "blocks"):
        module = getattr(visual, name, None)
        if module is not None:
            yield name, module


def _set_native_qwen_vit_trainable(visual, trainable: bool) -> None:
    for _, module in _native_qwen_vit_modules(visual):
        for parameter in module.parameters():
            parameter.requires_grad = trainable


def set_model(model_args, model, flow_model=None):
    """Configure freeze/unfreeze for model parameters.
    Args:
        model_args: ModelArguments
        model: Qwen3VLForConditionalGeneration (or PeftModel wrapping it)
        flow_model: FlowMatchingWithExpert, if Stage 3
    """
    # Qwen3VLForConditionalGeneration wraps the actual model under .model
    visual = model.model.visual

    # Start from a fail-closed visual policy.  SpaVLA embeds the external VGGT
    # encoder below ``visual``; unlike upstream Qwen/StarVLA, setting every
    # visual parameter trainable would silently full-tune VGGT as well.
    for parameter in visual.parameters():
        parameter.requires_grad = False
    _set_native_qwen_vit_trainable(visual, model_args.tune_mm_vision)

    if model_args.tune_mm_mlp:
        for n, p in visual.merger.named_parameters():
            p.requires_grad = True
        if hasattr(visual, 'deepstack_merger_list'):
            for p in visual.deepstack_merger_list.parameters():
                p.requires_grad = True
    else:
        for n, p in visual.merger.named_parameters():
            p.requires_grad = False
        if hasattr(visual, 'deepstack_merger_list'):
            for p in visual.deepstack_merger_list.parameters():
                p.requires_grad = False

    # ViT LoRA: inject into last N blocks, only LoRA params are trainable
    if model_args.tune_vit_lora:
        from qwenvl.model.vggt_cross_attention import inject_vit_lora
        vit_lora_stats = inject_vit_lora(
            visual, num_layers=model_args.vit_lora_layers,
            r=model_args.vit_lora_r, alpha=model_args.vit_lora_alpha,
            target_scope=model_args.vit_lora_target_scope,
        )
        rank0_print(
            "[set_model] QwenViT LoRA: "
            f"scope={vit_lora_stats['target_scope']}, "
            f"layers={vit_lora_stats['selected_layers']}/"
            f"{vit_lora_stats['total_layers']}, "
            f"new={vit_lora_stats['wrapped_modules']}, "
            f"existing={vit_lora_stats['existing_modules']}, "
            f"params={vit_lora_stats['adapter_parameters']:,}"
        )

    if model_args.tune_mm_llm:
        for n, p in model.model.language_model.named_parameters():
            p.requires_grad = True
        for p in model.lm_head.parameters():
            p.requires_grad = True
    else:
        for n, p in model.model.language_model.named_parameters():
            # Preserve LoRA params injected by peft
            if 'lora_' in n:
                continue
            p.requires_grad = False
        for p in model.lm_head.parameters():
            p.requires_grad = False

    if hasattr(visual, 'vggt_ca'):
        if model_args.tune_vggt_ca:
            for p in visual.vggt_ca.parameters():
                p.requires_grad = True
        else:
            for p in visual.vggt_ca.parameters():
                p.requires_grad = False

    # CameraFiLMCrossAttn — tune when tune_vggt_ca is True
    if hasattr(visual, 'camera_film_xattn'):
        # Only reset zero-init when loading from base model (not from fine-tuned ckpt)
        # from_pretrained's _init_weights overrides our zero-init with random normal
        if not _ckpt_has_key_prefix(model_args.model_name_or_path, "model.visual.camera_film_xattn"):
            rank0_print("[set_model] camera_film_xattn not in checkpoint → applying zero-init")
            visual.camera_film_xattn.reset_zero_init()
        else:
            rank0_print("[set_model] camera_film_xattn loaded from checkpoint → keeping trained weights")
        if model_args.tune_vggt_ca:
            for p in visual.camera_film_xattn.parameters():
                p.requires_grad = True
        else:
            for p in visual.camera_film_xattn.parameters():
                p.requires_grad = False

    # v3: GeometryFeatureMerger list — tune when tune_vggt_ca is True
    if hasattr(visual, 'geometry_merger_list'):
        if not _ckpt_has_key_prefix(model_args.model_name_or_path, "model.visual.geometry_merger_list"):
            rank0_print("[set_model] geometry_merger_list not in checkpoint → applying zero-init")
            for gm in visual.geometry_merger_list:
                gm.reset_zero_init()
        else:
            rank0_print("[set_model] geometry_merger_list loaded from checkpoint → keeping trained weights")
        if model_args.tune_vggt_ca:
            for p in visual.geometry_merger_list.parameters():
                p.requires_grad = True
        else:
            for p in visual.geometry_merger_list.parameters():
                p.requires_grad = False

    # Distillation projectors
    if hasattr(visual, 'distill_loss'):
        if model_args.distill_lambda > 0:
            for p in visual.distill_loss.student_projs.parameters():
                p.requires_grad = True
            for p in visual.distill_loss.teacher_projs.parameters():
                p.requires_grad = True
        else:
            for p in visual.distill_loss.student_projs.parameters():
                p.requires_grad = False
            for p in visual.distill_loss.teacher_projs.parameters():
                p.requires_grad = False

    if hasattr(visual, 'vggt_encoder') and model_args.vggt_model_path:
        if model_args.vggt_micro_batch_size < 1:
            raise ValueError("vggt_micro_batch_size must be a positive integer")
        if (
            model_args.vggt_require_single_frame_scenes
            and model_args.vggt_micro_batch_size < 2
        ):
            raise ValueError(
                "vggt_require_single_frame_scenes requires "
                "vggt_micro_batch_size >= 2"
            )
        visual.vggt_micro_batch_size = model_args.vggt_micro_batch_size
        visual.vggt_require_single_frame_scenes = (
            model_args.vggt_require_single_frame_scenes
        )
        visual.vggt_encoder.enable_strict_fastpath = bool(
            model_args.enable_strict_fastpath
        )
        if visual.vggt_encoder.vggt is None:
            visual.vggt_encoder.load_model(model_args.vggt_model_path)
        rank0_print(
            "[set_model] VGGT equal-view scene microbatch: "
            f"{model_args.vggt_micro_batch_size}; require_single_frame_scenes="
            f"{model_args.vggt_require_single_frame_scenes}; strict_fastpath="
            f"{model_args.enable_strict_fastpath}"
        )

    # Stage 3: Action Expert setup
    if model_args.tune_action_expert and flow_model is not None:
        # Blanket freeze VLM first
        for p in model.parameters():
            p.requires_grad = False
        # Stage 3b: respect tune_mm_llm
        if model_args.tune_mm_llm:
            # With LoRA: only LoRA params are trainable (not full LLM unfreeze)
            # Without LoRA: unfreeze all LLM params
            # merge_and_unload() may leave harmless peft_config metadata on the
            # returned base model, so the attribute alone is not proof that
            # adapters still exist.
            has_text_lora_parameters = any(
                "language_model" in name and "lora_" in name
                for name, _ in model.named_parameters()
            )
            if not has_text_lora_parameters:
                for p in model.model.language_model.parameters():
                    p.requires_grad = True
                for p in model.lm_head.parameters():
                    p.requires_grad = True
            else:
                # Re-enable only language adapters after blanket freeze. Vision
                # adapters have an independent switch below.
                for n, p in model.named_parameters():
                    if "language_model" in n and "lora_" in n:
                        p.requires_grad = True

        if model_args.tune_mm_vision:
            _set_native_qwen_vit_trainable(visual, True)

        # QwenViT LoRA is independent of text supervision. With KI disabled the
        # action loss reaches these adapters through the VLM visual stream.
        if model_args.tune_vit_lora:
            vit_lora_params = 0
            for name, parameter in visual.named_parameters():
                if name.endswith("lora_A") or name.endswith("lora_B"):
                    parameter.requires_grad = True
                    vit_lora_params += parameter.numel()
            if vit_lora_params == 0:
                raise RuntimeError(
                    "tune_vit_lora=True but no QwenViT LoRA parameters exist"
                )

        # PEFT freezes the whole wrapped base and the Stage-3 blanket freeze
        # above intentionally repeats that. Re-enable connector *base weights*
        # explicitly so tune_mm_mlp/tune_vggt_ca remain meaningful in action
        # training instead of being silently overridden.
        if model_args.tune_mm_mlp:
            for parameter in visual.merger.parameters():
                parameter.requires_grad = True
            if hasattr(visual, "deepstack_merger_list"):
                for parameter in visual.deepstack_merger_list.parameters():
                    parameter.requires_grad = True
        if model_args.tune_vggt_ca:
            for connector_name in (
                "vggt_ca",
                "camera_film_xattn",
                "geometry_merger_list",
            ):
                connector = getattr(visual, connector_name, None)
                if connector is not None:
                    for parameter in connector.parameters():
                        parameter.requires_grad = True
        if model_args.distill_lambda > 0 and hasattr(visual, "distill_loss"):
            for parameter in visual.distill_loss.student_projs.parameters():
                parameter.requires_grad = True
            for parameter in visual.distill_loss.teacher_projs.parameters():
                parameter.requires_grad = True
        # Unfreeze action expert params
        for name, p in flow_model.named_parameters():
            if name.startswith("vlm."):
                continue
            p.requires_grad = True
        # DINOv2 backbone freeze control (independent from VGGT's internal DINOv2)
        dino_stats = configure_dino_backbone(flow_model, model_args.tune_dino)
        if dino_stats["total"]:
            state = "trainable" if model_args.tune_dino else "frozen"
            rank0_print(
                f"[set_model] DINOv2 backbone {state}: "
                f"{dino_stats['trainable']:,}/{dino_stats['total']:,} trainable params "
                "(scene merger/proj remain trainable)"
            )
        # Zero-init if action expert is newly created (not loaded from checkpoint)
        _ae_ckpt = getattr(model_args, 'action_expert_ckpt', None)
        _has_ae_weights = not model_args.reinit_action_expert and (
            _ckpt_has_key_prefix(model_args.model_name_or_path, "action_expert_layers")
            or _ckpt_has_key_prefix(model_args.model_name_or_path, "dit_blocks")
            or _ckpt_has_key_prefix(model_args.model_name_or_path, "action_queries")
            or (_ae_ckpt and _ckpt_has_key_prefix(_ae_ckpt, "action_expert_layers"))
            or (_ae_ckpt and _ckpt_has_key_prefix(_ae_ckpt, "dit_blocks"))
            or (_ae_ckpt and _ckpt_has_key_prefix(_ae_ckpt, "action_queries"))
        )
        if not _has_ae_weights:
            reason = (
                "explicitly reinitialized"
                if model_args.reinit_action_expert
                else "not in checkpoint"
            )
            rank0_print(f"[set_model] action_expert {reason} → applying zero-init")
            flow_model.reset_zero_init()
        else:
            rank0_print("[set_model] action_expert loaded from checkpoint → keeping trained weights")

    # The external VGGT encoder is never part of full-QwenViT tuning.  Keep the
    # invariant explicit after every other unfreeze branch and fail closed if a
    # future refactor violates it.
    vggt_encoder = getattr(visual, "vggt_encoder", None)
    if vggt_encoder is not None:
        for parameter in vggt_encoder.parameters():
            parameter.requires_grad = False
        trainable_vggt = sum(
            parameter.numel()
            for parameter in vggt_encoder.parameters()
            if parameter.requires_grad
        )
        if trainable_vggt:
            raise RuntimeError(
                "External VGGT trainability contract failed: "
                f"{trainable_vggt:,} parameters remain trainable"
            )

    # Model diagnostics must use global rank, not local rank, on multi-node jobs.
    target_model = flow_model if flow_model is not None else model
    if is_global_rank_zero():
        print(target_model)

    # Print trainable parameter summary
    trainable_params = 0
    total_params = 0
    trainable_details = {}
    for n, p in target_model.named_parameters():
        total_params += p.numel()
        if p.requires_grad:
            trainable_params += p.numel()
            # Group by top-level module
            group = n.split('.')[0] if '.' in n else n
            # More granular for visual submodules
            parts = n.split('.')
            if len(parts) >= 3 and parts[0] == 'model' and parts[1] == 'visual':
                group = '.'.join(parts[:3])
            trainable_details[group] = trainable_details.get(group, 0) + p.numel()
    if is_global_rank_zero():
        print(f"{'='*60}")
        print(f"Trainable params: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
        for group, count in sorted(trainable_details.items(), key=lambda x: -x[1]):
            print(f"  {group}: {count:,}")
        print(f"{'='*60}")


def _config_is_qwen3vl(model_path):
    """Check if a checkpoint's config.json indicates qwen3_vl model_type."""
    import json
    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
        return cfg.get("model_type", "") == "qwen3_vl"
    return False


def train(attn_implementation="flash_attention_2"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    if model_args.tune_mm_vision and model_args.tune_vit_lora:
        raise ValueError(
            "Full QwenViT tuning and QwenViT LoRA are mutually exclusive: "
            "set only one of tune_mm_vision/tune_vit_lora"
        )
    if training_args.merge_loaded_vit_lora_for_full_vision:
        if not model_args.tune_mm_vision or training_args.freeze_vlm:
            raise ValueError(
                "merge_loaded_vit_lora_for_full_vision requires "
                "tune_mm_vision=True and freeze_vlm=False"
            )
    training_args.loaded_text_lora_merged = False
    training_args.loaded_text_lora_merge_verification = None
    training_args.loaded_vision_lora_merged = False

    policy_bundle = (
        model_args.tune_action_expert
        and (Path(model_args.model_name_or_path) / "vggt_config.json").is_file()
        and _ckpt_has_key_prefix(model_args.model_name_or_path, "vlm.")
    )
    if policy_bundle:
        from qwenvl.model.policy_checkpoint import build_policy_vlm

        model = build_policy_vlm(
            Qwen3VLForConditionalGeneration, model_args.model_name_or_path,
            torch.bfloat16 if training_args.bf16 else None, attn_implementation,
        )
        data_args.model_type = "qwen3vl"
    elif "qwen3" in model_args.model_name_or_path.lower() and "a" in Path(model_args.model_name_or_path.rstrip("/")).name.lower() and "stage" not in Path(model_args.model_name_or_path.rstrip("/")).name.lower():
        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    elif "qwen3" in model_args.model_name_or_path.lower() or _config_is_qwen3vl(model_args.model_name_or_path):
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    elif "qwen2.5" in model_args.model_name_or_path.lower():
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen2.5vl"
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen2vl"

    rank0_print(
        f"the initialized model is {model_args.model_name_or_path}; "
        f"class={model.__class__.__name__}"
    )

    def _configure_runtime_flags(tag, wrapped_model):
        """Set opt-in runtime flags through Flow/PEFT wrappers."""

        inner = getattr(wrapped_model, "_vlm_inner", None)
        if inner is None:
            inner = wrapped_model
            if hasattr(inner, "base_model") and hasattr(
                inner.base_model, "model"
            ):
                candidate = inner.base_model.model
                if hasattr(candidate, "lm_head"):
                    inner = candidate

        root_model = getattr(inner, "model", inner)
        visual = getattr(root_model, "visual", None)
        strict_fastpath = bool(model_args.enable_strict_fastpath)
        reuse_vlm_action_kv = bool(model_args.reuse_vlm_action_kv)
        compact_action_batch = bool(model_args.compact_action_batch)
        numeric_debug = bool(model_args.numeric_debug_checks)
        for target in (wrapped_model, inner, root_model, visual):
            if target is None:
                continue
            target._spavla_enable_strict_fastpath = strict_fastpath
            target._spavla_reuse_vlm_action_kv = reuse_vlm_action_kv
            target._spavla_compact_action_batch = compact_action_batch
            target._spavla_numeric_debug_checks = numeric_debug
        if visual is not None and hasattr(visual, "vggt_encoder"):
            visual.vggt_encoder.enable_strict_fastpath = strict_fastpath
        rank0_print(
            f"[runtime] {tag}: strict_fastpath={strict_fastpath}, "
            f"reuse_vlm_action_kv={reuse_vlm_action_kv}, "
            f"compact_action_batch={compact_action_batch}, "
            f"numeric_debug_checks={numeric_debug}"
        )

    def _check_inv_freq(tag, m):
        # Resolve FlowMatchingWithExpert and PEFT wrappers to the conditional
        # generation model before looking for the visual RoPE cache.
        inner = getattr(m, "_vlm_inner", None)
        if inner is None:
            inner = m
            if hasattr(inner, "base_model") and hasattr(inner.base_model, "model"):
                inner = inner.base_model.model
        rope = getattr(
            getattr(getattr(inner, "model", inner), "visual", None),
            "rotary_pos_emb",
            None,
        )
        if rope is not None and hasattr(rope, "inv_freq"):
            # Repair every rank's private model copy. Only the diagnostic print is
            # rank zero.
            ok, repaired, absmax = repair_vision_inv_freq(rope)
            rank0_print(
                f"[inv_freq check] {tag}: dtype={rope.inv_freq.dtype}, "
                f"valid={ok}, absmax={absmax:.6f}, repaired={repaired}"
            )
            if not ok:
                raise RuntimeError(f"Vision RoPE cache remains invalid at {tag}")
        else:
            rank0_print(
                f"[inv_freq check] {tag}: rotary_pos_emb not found, "
                f"model type={type(m).__name__}"
            )

    _configure_runtime_flags('after from_pretrained', model)
    _check_inv_freq('after from_pretrained', model)
    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
    )

    if data_args.data_flatten or data_args.data_packing:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False
    model.config.distill_lambda = model_args.distill_lambda

    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
    )

    # Replace tool tokens with task-specific tokens (reuse same IDs/embeddings)
    _replace_special_tokens(tokenizer)
    _replace_special_tokens(processor.tokenizer)

    # ── LoRA injection: deferred to after checkpoint loading when Stage 3 ──
    # For non-Stage-3, inject LoRA here. For Stage 3, inject after flow_model.load_state_dict
    # to avoid key mismatch (LoRA changes state_dict keys: q_proj.weight → q_proj.base_layer.weight).
    if training_args.lora_enable and not model_args.tune_action_expert:
        from peft import LoraConfig, get_peft_model, TaskType
        rank0_print("LLM LoRA enabled (non-Stage-3)")

        lora_config = LoraConfig(
            r=training_args.lora_r or 64,
            lora_alpha=training_args.lora_alpha or 128,
            lora_dropout=training_args.lora_dropout or 0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            exclude_modules=".*visual.*",  # Don't inject LoRA into vision modules (camera_film_xattn etc.)
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)

    # ── Stage 3: Wrap with FlowMatchingWithExpert if action expert enabled ──
    flow_model = None
    _ae_ckpt_path = None
    _auto_ckpt_path = None
    if model_args.tune_action_expert:
        from qwenvl.model.action_expert import FlowMatchingWithExpert, ActionExpertConfig
        import yaml as _yaml

        if model_args.dino_scene_micro_batch_size < 1:
            raise ValueError(
                "dino_scene_micro_batch_size must be a positive integer"
            )

        # Get VLM config (always needed for attention head matching)
        vlm_hidden_size = model.config.text_config.hidden_size
        vlm_num_heads = model.config.text_config.num_attention_heads
        vlm_num_kv_heads = model.config.text_config.num_key_value_heads
        vlm_head_dim = getattr(model.config.text_config, 'head_dim', vlm_hidden_size // vlm_num_heads)
        vlm_num_layers = model.config.text_config.num_hidden_layers

        # Load from YAML config if provided, else fall back to CLI args
        if model_args.action_expert_config:
            with open(model_args.action_expert_config, "r") as _f:
                ae_cfg = _yaml.safe_load(_f)
            rank0_print(f"[Stage 3] Loaded action expert config from {model_args.action_expert_config}")
            dimension_contract = resolve_action_state_dimensions(
                action_dim=int(ae_cfg.get("action_dim", model_args.action_dim)),
                state_dim=int(ae_cfg.get("state_dim", model_args.state_dim)),
                configured_max_action_dim=int(
                    ae_cfg.get("max_action_dim", model_args.max_action_dim)
                ),
                configured_max_state_dim=int(
                    ae_cfg.get("max_state_dim", model_args.max_state_dim)
                ),
                use_padding=model_args.use_action_state_padding,
            )
            action_config = ActionExpertConfig(
                action_head_type=ae_cfg.get("action_head_type", "lingbot"),
                hidden_size=ae_cfg.get("hidden_size", 512),
                num_attention_heads=vlm_num_heads,
                num_key_value_heads=vlm_num_kv_heads,
                head_dim=vlm_head_dim,
                num_layers=vlm_num_layers,
                intermediate_size=ae_cfg.get("intermediate_size", 1536),
                max_action_dim=dimension_contract.max_action_dim,
                max_state_dim=dimension_contract.max_state_dim,
                n_action_steps=ae_cfg.get("n_action_steps", 16),
                num_inference_steps=ae_cfg.get("num_inference_steps", 10),
                flow_loss_weight=ae_cfg.get("flow_loss_weight", 1.0),
                flow_loss_type=ae_cfg.get("flow_loss_type", model_args.flow_loss_type),
                lm_loss_weight=ae_cfg.get("lm_loss_weight", 1.0),
                # Knowledge Isolation. YAML wins, --use_ki is the fallback. Previously this
                # was never passed and _forward_lingbot hardcoded use_ki=True, so the CLI flag
                # was dead and flow_loss could never reach the VLM.
                use_ki=ae_cfg.get("use_ki", model_args.use_ki),
                enable_dino=ae_cfg.get("enable_dino", False),
                dino_model_name=ae_cfg.get("dino_model_path", ""),
                num_scene_tokens=ae_cfg.get("num_scene_tokens", 64),
                scene_resampler_depth=ae_cfg.get("scene_resampler_depth", 4),
                scene_resampler_heads=ae_cfg.get("scene_resampler_heads", 8),
                dino_scene_micro_batch_size=(
                    model_args.dino_scene_micro_batch_size
                ),
                # GR00T-specific
                dit_num_layers=ae_cfg.get("dit_num_layers", 12),
                dit_num_heads=ae_cfg.get("dit_num_heads", 8),
                dit_head_dim=ae_cfg.get("dit_head_dim", 64),
                dit_cross_attn_dim=ae_cfg.get("dit_cross_attn_dim", 0),
                num_future_tokens=ae_cfg.get("num_future_tokens", 4),
                interleave_self_attention=ae_cfg.get("interleave_self_attention", False),
                repeated_diffusion_steps=ae_cfg.get("repeated_diffusion_steps", 1),
                # VLA-Adapter-specific
                num_action_queries=ae_cfg.get("num_action_queries", 64),
                adapter_num_blocks=ae_cfg.get("adapter_num_blocks", 24),
                adapter_hidden_dim=ae_cfg.get("adapter_hidden_dim", 4096),
                use_proprio=ae_cfg.get("use_proprio", True),
            )
            # Sync relevant fields back to model_args for set_model()
            model_args.enable_dino = ae_cfg.get("enable_dino", False)
            model_args.dino_model_path = os.environ.get(
                "SPAVLA_DINO_MODEL_PATH",
                ae_cfg.get("dino_model_path", ""),
            )
            action_config.dino_model_name = model_args.dino_model_path
            model_args.tune_dino = ae_cfg.get("tune_dino", False)
            model_args.action_head_type = action_config.action_head_type
            model_args.action_expert_hidden_size = action_config.hidden_size
            model_args.action_expert_intermediate_size = (
                action_config.intermediate_size
            )
            model_args.action_dim = dimension_contract.action_dim
            model_args.state_dim = dimension_contract.state_dim
            model_args.max_action_dim = dimension_contract.max_action_dim
            model_args.max_state_dim = dimension_contract.max_state_dim
            model_args.n_action_steps = ae_cfg.get("n_action_steps", 16)
            model_args.flow_loss_weight = action_config.flow_loss_weight
            model_args.flow_loss_type = action_config.flow_loss_type
            model_args.lm_loss_weight = action_config.lm_loss_weight
            model_args.use_ki = action_config.use_ki
        else:
            dimension_contract = resolve_action_state_dimensions(
                action_dim=model_args.action_dim,
                state_dim=model_args.state_dim,
                configured_max_action_dim=model_args.max_action_dim,
                configured_max_state_dim=model_args.max_state_dim,
                use_padding=model_args.use_action_state_padding,
            )
            model_args.action_dim = dimension_contract.action_dim
            model_args.state_dim = dimension_contract.state_dim
            model_args.max_action_dim = dimension_contract.max_action_dim
            model_args.max_state_dim = dimension_contract.max_state_dim
            action_config = ActionExpertConfig(
                action_head_type=getattr(model_args, 'action_head_type', 'lingbot'),
                hidden_size=getattr(model_args, 'action_expert_hidden_size', 1024),
                num_attention_heads=vlm_num_heads,
                num_key_value_heads=vlm_num_kv_heads,
                head_dim=vlm_head_dim,
                num_layers=vlm_num_layers,
                intermediate_size=model_args.action_expert_intermediate_size,
                max_action_dim=model_args.max_action_dim,
                max_state_dim=model_args.max_state_dim,
                n_action_steps=model_args.n_action_steps,
                flow_loss_weight=model_args.flow_loss_weight,
                flow_loss_type=model_args.flow_loss_type,
                lm_loss_weight=model_args.lm_loss_weight,
                use_ki=model_args.use_ki,
                enable_dino=model_args.enable_dino,
                dino_model_name=model_args.dino_model_path,
                num_scene_tokens=model_args.num_scene_tokens,
                scene_resampler_depth=model_args.scene_resampler_depth,
                scene_resampler_heads=model_args.scene_resampler_heads,
                dino_scene_micro_batch_size=(
                    model_args.dino_scene_micro_batch_size
                ),
            )

        rank0_print(
            "[Stage 3] Action/state feature dimensions: "
            f"padding={'on' if dimension_contract.use_padding else 'off'}, "
            f"action={dimension_contract.action_dim}->"
            f"{dimension_contract.max_action_dim}, "
            f"state={dimension_contract.state_dim}->"
            f"{dimension_contract.max_state_dim}"
        )
        rank0_print(
            "[Stage 3] DINO scene microbatch: "
            f"{action_config.dino_scene_micro_batch_size}; "
            "scene resampler remains per-sample"
        )

        if model_args.reinit_action_expert:
            # Make the new action-side initialization reproducible across launches/ranks.
            # Trainer resets this seed again before data iteration, so flow noise remains
            # deterministic as well.
            transformers.set_seed(training_args.seed)
            rank0_print(
                "[Stage 3] reinit_action_expert=True: checkpoint loading will keep "
                f"only vlm.*; new action modules use seed={training_args.seed}"
            )

        flow_model = FlowMatchingWithExpert(model, action_config)
        rank0_print(f"[Stage 3] Created FlowMatchingWithExpert: "
                     f"head_type={action_config.action_head_type}, "
                     f"flow_loss_type={action_config.flow_loss_type}, "
                     f"flow_repeats={action_config.repeated_diffusion_steps}, "
                     f"use_ki={action_config.use_ki}, "
                     f"expert_hidden={action_config.hidden_size}, "
                     f"vlm_hidden={vlm_hidden_size}, "
                     f"heads={vlm_num_heads}×{vlm_head_dim}, "
                     f"layers={vlm_num_layers}, "
                     f"intermediate={action_config.intermediate_size}")

        # ── Load FlowMatchingWithExpert checkpoint ──
        # Two checkpoint locations are supported. Their actual text/vision
        # representation (native weights versus adapters) is detected below
        # and determines whether adapter modules are built before or after the
        # parent state dict is loaded.
        _ae_ckpt_path = getattr(model_args, 'action_expert_ckpt', None)
        _auto_ckpt_path = model_args.model_name_or_path if (
            not _ae_ckpt_path and _ckpt_has_key_prefix(model_args.model_name_or_path, "vlm.")
        ) else None

        def _load_flow_sd(ckpt_path, vlm_only=False):
            """Load state_dict from a FlowMatchingWithExpert checkpoint."""
            from qwenvl.train.bridge_utils import validate_flow_checkpoint_keys

            if vlm_only:
                stats = load_selected_safetensors(
                    flow_model,
                    ckpt_path,
                    predicate=lambda key: key.startswith("vlm."),
                )
                _missing = stats["missing_selected_targets"]
                _unexpected = stats["unexpected"]
                rank0_print(
                    "[Stage 3] reinit_action_expert=True: streamed "
                    f"{len(stats['loaded_keys'])}/{stats['selected_count']} selected "
                    f"vlm.* tensors; skipped "
                    f"{stats['total_count'] - stats['selected_count']} non-VLM tensors "
                    f"from {ckpt_path}"
                )
            else:
                _sd = load_full_checkpoint_state_dict(ckpt_path)
                if not _sd:
                    raise FileNotFoundError(
                        f"No supported checkpoint weights found in {ckpt_path}"
                    )
                validate_checkpoint_action_state_dimensions(
                    _sd,
                    max_action_dim=action_config.max_action_dim,
                    max_state_dim=action_config.max_state_dim,
                    checkpoint_path=str(ckpt_path),
                )
                _missing, _unexpected = flow_model.load_state_dict(
                    _sd,
                    strict=bool(policy_bundle),
                )
                del _sd

            _validation = validate_flow_checkpoint_keys(
                list(_missing), list(_unexpected)
            )
            _real_missing = _validation["real_missing"]
            _allowed_unexpected = _validation["allowed_unexpected"]

            rank0_print(
                f"[Stage 3] Loaded FlowMatchingWithExpert weights from {ckpt_path}: "
                f"{len(_real_missing)} real missing, "
                f"{len(_allowed_unexpected)} allowlisted VGGT unexpected"
            )
            if _allowed_unexpected:
                from collections import Counter as _Counter

                def _unexpected_group(key):
                    for vggt_prefix in (
                        "vlm.base_model.model.model.visual.vggt_encoder.vggt",
                        "vlm.model.visual.vggt_encoder.vggt",
                    ):
                        if key.startswith(vggt_prefix):
                            return vggt_prefix
                    return ".".join(key.split(".")[:6])

                _groups = _Counter(
                    _unexpected_group(k) for k in _allowed_unexpected
                )
                rank0_print(
                    "[Stage 3] Allowlisted unexpected key groups: "
                    f"{_groups.most_common(10)}"
                )

        # Case (b): auto-detected vlm.* checkpoint — load before LoRA injection
        if _auto_ckpt_path:
            rank0_print(f"[Stage 3] Auto-detected vlm.* checkpoint at {_auto_ckpt_path}")
            _load_flow_sd(
                _auto_ckpt_path,
                vlm_only=model_args.reinit_action_expert,
            )

    _stage3_parent_path = _ae_ckpt_path or _auto_ckpt_path
    _parent_has_vit_lora = _ckpt_has_vit_lora(_stage3_parent_path)
    _parent_has_text_lora = _ckpt_has_text_lora(_stage3_parent_path)
    _parent_vision_lora_contract = _checkpoint_vision_lora_contract(
        _stage3_parent_path
    )
    _parent_text_lora_contract = _checkpoint_text_lora_contract(
        _stage3_parent_path
    )

    if (
        _parent_vision_lora_contract is not None
        and bool(_parent_vision_lora_contract.get("enabled", False))
        != _parent_has_vit_lora
    ):
        raise ValueError(
            "Parent QwenViT LoRA manifest disagrees with checkpoint keys"
        )
    if (
        _parent_text_lora_contract is not None
        and bool(_parent_text_lora_contract.get("enabled", False))
        != _parent_has_text_lora
    ):
        raise ValueError(
            "Parent text-LoRA manifest disagrees with checkpoint keys"
        )

    # A parent with custom QwenViT LoRA needs a temporary matching module
    # structure. It is either kept as the requested adapter representation or
    # merged immediately after loading for full native-QwenViT tuning.
    if _parent_has_vit_lora:
        if not (
            model_args.tune_vit_lora
            or training_args.merge_loaded_vit_lora_for_full_vision
        ):
            raise ValueError(
                "Stage-3 checkpoint contains QwenViT LoRA; enable either "
                "tune_vit_lora or merge_loaded_vit_lora_for_full_vision"
            )
        if (
            model_args.tune_vit_lora
            and _parent_vision_lora_contract is not None
        ):
            _validate_requested_vit_lora_contract(
                model_args, _parent_vision_lora_contract
            )
        vision_load_contract = _parent_vision_lora_contract or {
            "layers": model_args.vit_lora_layers,
            "r": model_args.vit_lora_r,
            "alpha": model_args.vit_lora_alpha,
            "target_scope": model_args.vit_lora_target_scope,
        }
        from qwenvl.model.vggt_cross_attention import inject_vit_lora

        preloaded_vit_lora = inject_vit_lora(
            model.model.visual,
            num_layers=int(vision_load_contract["layers"]),
            r=int(vision_load_contract["r"]),
            alpha=int(vision_load_contract["alpha"]),
            target_scope=str(
                vision_load_contract.get("target_scope", "attention")
            ),
        )
        rank0_print(
            "[Stage 3] Injected parent QwenViT LoRA structure before load: "
            f"{preloaded_vit_lora}"
        )

    _text_lora_load_mode = _resolve_text_lora_load_mode(
        has_stage3_parent=bool(_stage3_parent_path),
        parent_has_text_lora=_parent_has_text_lora,
        lora_enable=bool(training_args.lora_enable),
        merge_loaded_lora_for_full_llm=bool(
            training_args.merge_loaded_lora_for_full_llm
        ),
    )

    def _inject_stage3_text_lora(*, use_parent_contract: bool) -> None:
        """Wrap the already-selected VLM representation with text LoRA."""

        nonlocal model
        if flow_model is None:
            raise ValueError("Stage-3 text LoRA requires an action flow model")
        from peft import LoraConfig, get_peft_model, TaskType
        text_load_contract = (
            _parent_text_lora_contract
            if use_parent_contract and _parent_text_lora_contract is not None
            else {}
        )
        lora_config = LoraConfig(
            r=int(text_load_contract.get("r", training_args.lora_r or 64)),
            lora_alpha=int(
                text_load_contract.get(
                    "alpha", training_args.lora_alpha or 128
                )
            ),
            lora_dropout=float(
                text_load_contract.get(
                    "dropout", training_args.lora_dropout or 0.05
                )
                or 0.0
            ),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            exclude_modules=".*visual.*",
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        flow_model.vlm = get_peft_model(flow_model.vlm, lora_config)
        model = flow_model.vlm  # update model reference
        rank0_print(
            "[Stage 3b] Injected text LoRA into VLM: "
            f"r={lora_config.r}, alpha={lora_config.lora_alpha}, "
            f"source={'parent contract' if use_parent_contract else 'fresh config'}"
        )

    # Adapter parents require the PEFT representation before loading. Native
    # full parents deliberately remain unwrapped until their strict load has
    # completed below.
    if _text_lora_load_mode == "before_parent":
        _inject_stage3_text_lora(
            use_parent_contract=bool(
                training_args.merge_loaded_lora_for_full_llm
            )
        )
    elif _text_lora_load_mode == "after_parent":
        rank0_print(
            "[Stage 3b] Deferring fresh text LoRA injection until after the "
            "native full parent is loaded"
        )

    # Explicit action parent. Adapter parents were wrapped above; native full
    # parents are intentionally still plain at this point.
    if model_args.tune_action_expert and _ae_ckpt_path:
        rank0_print(f"[Stage 3] Loading from action_expert_ckpt: {_ae_ckpt_path}")
        _load_flow_sd(
            _ae_ckpt_path,
            vlm_only=model_args.reinit_action_expert,
        )

    if _text_lora_load_mode == "after_parent":
        _inject_stage3_text_lora(use_parent_contract=False)

    if training_args.merge_loaded_lora_for_full_llm:
        if flow_model is None:
            raise ValueError(
                "merge_loaded_lora_for_full_llm requires Stage-3"
            )
        if not model_args.tune_mm_llm or training_args.freeze_vlm:
            raise ValueError(
                "merge_loaded_lora_for_full_llm requires tune_mm_llm=True "
                "and freeze_vlm=False"
            )
        if _parent_has_text_lora:
            if not hasattr(flow_model.vlm, "merge_and_unload"):
                raise TypeError(
                    "Loaded VLM is not a PEFT model; cannot merge checkpoint LoRA"
                )
            rank0_print(
                "[Stage 3b] Merging loaded LoRA into Qwen for full-LLM tuning"
            )
            text_num_hidden_layers = int(
                flow_model.vlm.config.text_config.num_hidden_layers
            )
            expected_text_lora_modules = (
                text_num_hidden_layers * len(_TEXT_LORA_PROJECTION_NAMES)
            )
            text_lora_merge_snapshot = _snapshot_text_lora_merge_probes(
                flow_model.vlm,
                expected_modules=expected_text_lora_modules,
            )
            flow_model.vlm = flow_model.vlm.merge_and_unload(safe_merge=True)
            model = flow_model.vlm
            training_args.loaded_text_lora_merged = True
            training_args.loaded_text_lora_merge_verification = (
                _verify_text_lora_merge_probes(
                    flow_model.vlm,
                    text_lora_merge_snapshot,
                    expected_modules=expected_text_lora_modules,
                )
            )
            rank0_print(
                "[Stage 3b] LoRA numerical merge verification passed: "
                f"{training_args.loaded_text_lora_merge_verification}"
            )
        else:
            model = flow_model.vlm
            rank0_print(
                "[Stage 3b] Parent already stores full LLM weights; "
                "skipping text-LoRA reconstruction"
            )
        remaining_lora = [
            name
            for name, _ in model.named_parameters()
            if "language_model" in name and "lora_" in name
        ]
        if remaining_lora:
            raise RuntimeError(
                "LoRA merge left adapter parameters behind: "
                f"{remaining_lora[:8]}"
            )
        # From this point onward the actual training model is plain Qwen.  This
        # also makes optimizer grouping and the run manifest report full tuning
        # rather than the temporary adapter-loading representation.
        training_args.lora_enable = False
        rank0_print(
            "[Stage 3b] LoRA merge complete: adapters removed; full Qwen "
            "language-model parameters will be optimized"
        )

    if training_args.merge_loaded_vit_lora_for_full_vision:
        if flow_model is None:
            raise ValueError(
                "merge_loaded_vit_lora_for_full_vision requires Stage-3"
            )
        if _parent_has_vit_lora:
            from qwenvl.model.vggt_cross_attention import merge_vit_lora

            vision_merge_stats = merge_vit_lora(
                flow_model._vlm_inner.model.visual,
                safe_merge=True,
            )
            if vision_merge_stats["merged_modules"] == 0:
                raise RuntimeError(
                    "Parent declared QwenViT LoRA but no adapters were merged"
                )
            training_args.loaded_vision_lora_merged = True
            rank0_print(
                "[Stage 3b] QwenViT LoRA merge complete: "
                f"{vision_merge_stats}"
            )
        else:
            rank0_print(
                "[Stage 3b] Parent already stores full QwenViT weights; "
                "skipping vision-LoRA reconstruction"
            )
        model_args.tune_vit_lora = False

    if (
        model_args.tune_action_expert
        and model_args.reset_dino_backbone_from_pretrained
    ):
        if flow_model is None or not model_args.enable_dino:
            raise ValueError(
                "reset_dino_backbone_from_pretrained requires an enabled DINO "
                "action encoder"
            )
        from transformers import AutoModel

        rank0_print(
            "[Stage 3] Replacing only dino_encoder.dino from pretrained: "
            f"{model_args.dino_model_path}"
        )
        pretrained_dino = AutoModel.from_pretrained(model_args.dino_model_path)
        reset_stats = replace_dino_backbone(flow_model, pretrained_dino)
        del pretrained_dino
        rank0_print(
            "[Stage 3] Original DINO backbone restored strictly: "
            f"{reset_stats['tensors']} tensors, "
            f"{reset_stats['parameters']:,} parameters; checkpoint action/LoRA/"
            "scene-tokenizer weights retained"
        )

    # Always call set_model to handle freeze/unfreeze for vision, vggt_ca, ViT LoRA, etc.
    # When peft wraps the model, the underlying model is at model.model (PeftModel.model)
    underlying_model = model.model if training_args.lora_enable else model
    set_model(model_args, underlying_model, flow_model=flow_model)
    _configure_runtime_flags('after set_model', flow_model or model)
    _check_inv_freq('after set_model', model)

    if training_args.merge_loaded_lora_for_full_llm:
        language_model = flow_model._vlm_inner.model.language_model
        total_llm = sum(parameter.numel() for parameter in language_model.parameters())
        trainable_llm = sum(
            parameter.numel()
            for parameter in language_model.parameters()
            if parameter.requires_grad
        )
        if trainable_llm != total_llm or total_llm < 1_000_000_000:
            raise RuntimeError(
                "Full-LLM trainability contract failed: "
                f"{trainable_llm:,}/{total_llm:,} parameters trainable"
            )
        rank0_print(
            "[full_llm] Trainability contract OK: "
            f"{trainable_llm:,}/{total_llm:,} language-model parameters"
        )

    if model_args.tune_mm_vision:
        visual = flow_model._vlm_inner.model.visual
        native_vit_parameters = [
            parameter
            for _, module in _native_qwen_vit_modules(visual)
            for parameter in module.parameters()
        ]
        total_vit = sum(parameter.numel() for parameter in native_vit_parameters)
        trainable_vit = sum(
            parameter.numel()
            for parameter in native_vit_parameters
            if parameter.requires_grad
        )
        trainable_vggt = sum(
            parameter.numel()
            for parameter in visual.vggt_encoder.parameters()
            if parameter.requires_grad
        )
        remaining_vit_lora = [
            name
            for name, _ in visual.blocks.named_parameters()
            if "lora_" in name
        ]
        if (
            total_vit == 0
            or trainable_vit != total_vit
            or trainable_vggt != 0
            or remaining_vit_lora
        ):
            raise RuntimeError(
                "Full-QwenViT trainability contract failed: "
                f"native={trainable_vit:,}/{total_vit:,}, "
                f"VGGT={trainable_vggt:,}, "
                f"remaining_lora={remaining_vit_lora[:8]}"
            )
        rank0_print(
            "[full_qwenvit] Trainability contract OK: "
            f"{trainable_vit:,}/{total_vit:,} native QwenViT parameters; "
            "external VGGT frozen"
        )

    # Freeze entire VLM: all VLM params (including LoRA) frozen, only action expert trains
    if training_args.freeze_vlm:
        n_frozen = 0
        for n, p in model.named_parameters():
            p.requires_grad = False
            n_frozen += 1
        rank0_print(f"[freeze_vlm] Froze all {n_frozen} VLM parameters (including LoRA)")

    # Use flow_model for training if Stage 3
    train_model = flow_model if flow_model is not None else model

    data_module = make_supervised_data_module(processor, data_args=data_args,
                                              action_expert=model_args.tune_action_expert,
                                              max_action_dim=model_args.max_action_dim,
                                              max_state_dim=model_args.max_state_dim,
                                              n_action_steps=model_args.n_action_steps)

    supervision_modes = validate_reasoning_training_contract(
        train_dataset=data_module["train_dataset"],
        flow_model=flow_model,
        model_args=model_args,
        data_args=data_args,
    )
    if supervision_modes:
        rank0_print(
            "[supervision] Active per-sample modes: "
            f"{sorted(supervision_modes)}"
        )

    if is_global_rank_zero():
        from qwenvl.train.run_manifest import write_training_run_manifest

        manifest_path = write_training_run_manifest(
            output_dir=training_args.output_dir,
            training_args=training_args,
            model_args=model_args,
            data_args=data_args,
            train_dataset=data_module["train_dataset"],
            eval_dataset=data_module.get("eval_dataset"),
            flow_model=flow_model,
        )
        rank0_print(f"[manifest] Wrote training contract to {manifest_path}")

    # Pass dataset_names to flow model for per-dataset loss logging
    if flow_model is not None:
        train_ds = data_module.get("train_dataset")
        if train_ds is not None and hasattr(train_ds, "dataset_names"):
            flow_model.dataset_names = train_ds.dataset_names
            rank0_print(f"[Stage 3] Per-dataset loss logging: {train_ds.dataset_names}")

    # Callback to check inv_freq after first optimizer step
    from transformers import TrainerCallback
    class InvFreqCheckCallback(TrainerCallback):
        def __init__(self, check_fn, m):
            self._check = check_fn
            self._model = m
            self._done = False
        def on_step_end(self, args, state, control, **kwargs):
            if not self._done and state.global_step == 1:
                self._check('after first optimizer.step', self._model)
                self._done = True

    # ── Parameter Sanity Check Callback ──
    class ParamSanityCheckCallback(TrainerCallback):
        """Snapshot key params at step 0 and final step, then report deltas."""
        def __init__(self, fm):
            self._flow_model = fm
            self._snapshots = {}  # name → tensor (cpu clone)
            self._frozen_snapshots = {}
            self._enabled = fm is not None
            self._gradient_reported = False
            self._gradient_deferred_reported = False
            # The per-parameter hooks must survive the whole canary. A mixed
            # cotrain run can legally begin with a pure VQA batch, in which
            # case action parameters receive no gradient on optimizer step 1.
            # Keep connectivity hooks separate so they may be removed once all
            # expected branches have been observed without also disabling the
            # end-of-run parameter diagnostics.
            self._watch_gradient_handles = []
            self._connectivity_gradient_handles = []
            self._gradient_stats = {
                "LLM": {
                    "names": set(), "calls": 0, "sum_sq": 0.0,
                    "abs_max": 0.0,
                },
                "QwenViT": {
                    "names": set(), "calls": 0, "sum_sq": 0.0,
                    "abs_max": 0.0,
                },
                "action expert": {
                    "names": set(), "calls": 0, "sum_sq": 0.0,
                    "abs_max": 0.0,
                },
            }
            self._gradient_expected = {
                "LLM": bool(
                    model_args.tune_mm_llm and not training_args.freeze_vlm
                ),
                "QwenViT": bool(
                    (
                        model_args.tune_mm_vision
                        or model_args.tune_vit_lora
                    )
                    and not training_args.freeze_vlm
                ),
                "action expert": bool(model_args.tune_action_expert),
            }
            self._watch_gradient_stats = {}

        def _get_watch_params(self):
            """Return dict of name → param for key parameters to monitor."""
            fm = self._flow_model
            watch = {}

            def add_first(label, predicate):
                for parameter_name, parameter in fm.named_parameters():
                    if parameter.requires_grad and predicate(parameter_name):
                        watch[label] = parameter
                        return

            def add_last(label, predicate):
                candidate = None
                for parameter_name, parameter in fm.named_parameters():
                    if parameter.requires_grad and predicate(parameter_name):
                        candidate = parameter
                if candidate is not None:
                    watch[label] = candidate

            # Text and QwenViT adapters are distinct gradient paths. Do not
            # depend on module traversal order and accidentally validate only
            # one of them.
            add_first(
                "text_lora_B_sample",
                lambda name: (
                    "lora_B" in name
                    and ".language_model.layers." in name
                ),
            )
            add_first(
                "vit_lora_B_sample",
                lambda name: (
                    "lora_B" in name
                    and ".visual.blocks." in name
                ),
            )
            if "vit_lora_B_sample" not in watch:
                add_first(
                    "qwenvit_patch_embed_sample",
                    lambda name: ".visual.patch_embed." in name,
                )
                add_first(
                    "qwenvit_block0_sample",
                    lambda name: ".visual.blocks.0." in name,
                )
                add_last(
                    "qwenvit_last_block_sample",
                    lambda name: ".visual.blocks." in name,
                )
            # Explicitly cover every visual connector family enabled by
            # tune_mm_mlp/tune_vggt_ca. Prefer the first trainable tensor in
            # each family; hooks below prove action-loss connectivity even when
            # a short BF16 canary cannot yet represent an optimizer update.
            for label, marker in (
                ("native_merger_sample", ".visual.merger."),
                (
                    "deepstack_merger_sample",
                    ".visual.deepstack_merger_list.",
                ),
                ("vggt_ca_sample", ".visual.vggt_ca."),
                (
                    "camera_film_connector_sample",
                    ".visual.camera_film_xattn.",
                ),
                (
                    "geometry_merger_sample",
                    ".visual.geometry_merger_list.",
                ),
            ):
                add_first(label, lambda name, marker=marker: marker in name)

            # Backward-compatible fallback for architectures whose adapter
            # paths do not use the current text/vision names.
            for name, parameter in fm.named_parameters():
                if (
                    not any(key.endswith("lora_B_sample") for key in watch)
                    and "lora_B" in name
                    and parameter.requires_grad
                ):
                    watch["vlm_lora_B_sample"] = parameter
                    break
            if not any(key.endswith("lora_B_sample") for key in watch):
                for name, parameter in fm.named_parameters():
                    if (
                        name.startswith("vlm.")
                        and ".language_model.layers." in name
                        and parameter.requires_grad
                    ):
                        watch["vlm_full_sample"] = parameter
                        break
            if hasattr(fm, 'dino_encoder') and fm.dino_encoder is not None:
                enc = fm.dino_encoder
                watch['scene_queries'] = enc.scene_queries
                watch['layer_logits'] = enc.layer_logits
                watch['dino_proj.weight'] = enc.dino_proj.weight
                # First VGGT proj layer
                for idx_str, proj in enc.vggt_proj_layers.items():
                    watch[f'vggt_proj_{idx_str}.weight'] = proj.weight
                    break
                # First resampler block cross_attn_dino out_proj
                if len(enc.resampler_blocks) > 0:
                    watch['resampler_block0.xattn_dino.out_proj.weight'] = \
                        enc.resampler_blocks[0].cross_attn_dino.out_proj.weight
                    watch['resampler_block0.xattn_vggt.out_proj.weight'] = \
                        enc.resampler_blocks[0].cross_attn_vggt.out_proj.weight
                # DINOv2 backbone: first and last layer
                dino_layers = enc.dino.encoder.layer
                watch['dino.layer0.attn.qkv.weight'] = dino_layers[0].attention.attention.query.weight
                watch['dino.last_layer.attn.qkv.weight'] = dino_layers[-1].attention.attention.query.weight
            # Action expert: first and last layer
            if hasattr(fm, 'action_expert_layers') and len(fm.action_expert_layers) > 0:
                watch['action_layer0.q_proj.weight'] = fm.action_expert_layers[0].q_proj.weight
                watch['action_layer_last.q_proj.weight'] = fm.action_expert_layers[-1].q_proj.weight
            # action_out_proj (zero-init target)
            if hasattr(fm, 'action_out_proj'):
                watch['action_out_proj.weight'] = fm.action_out_proj.weight
            return watch

        def _get_frozen_watch_params(self):
            """Representative external VGGT tensors that must remain bit-identical."""
            candidates = [
                (name, parameter)
                for name, parameter in self._flow_model.named_parameters()
                if ".visual.vggt_encoder." in name
            ]
            if not candidates:
                return {}
            trainable = [name for name, parameter in candidates if parameter.requires_grad]
            if trainable:
                raise RuntimeError(
                    "external VGGT freeze contract violated before training: "
                    f"{trainable[:5]}"
                )
            frozen = {"external_vggt_first": candidates[0][1]}
            if len(candidates) > 1:
                frozen["external_vggt_last"] = candidates[-1][1]
            return frozen

        def on_step_begin(self, args, state, control, **kwargs):
            if not self._enabled or state.global_step != 0:
                return
            # Snapshot only trainable parameters. Frozen DINO parameters are an
            # intentional invariant in this run, not a "frozen bug".
            for name, p in self._get_watch_params().items():
                if not p.requires_grad:
                    continue
                self._snapshots[name] = p.data.detach().float().cpu().clone()
            for name, p in self._get_frozen_watch_params().items():
                self._frozen_snapshots[name] = p.data.detach().cpu().clone()
            if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
                return
            print("\n" + "=" * 70)
            print("[ParamSanityCheck] Snapshot taken at step 0")
            print(f"  Watching {len(self._snapshots)} parameters")
            for name, snap in self._snapshots.items():
                print(f"  {name}: shape={list(snap.shape)}, norm={snap.norm().item():.6f}, "
                      f"mean={snap.mean().item():.6f}, std={snap.std().item():.6f}")
            print(
                "  Frozen external VGGT representatives: "
                f"{sorted(self._frozen_snapshots)}"
            )
            print("=" * 70 + "\n")

        def on_train_begin(self, args, state, control, **kwargs):
            """Install lightweight hooks before ZeRO hides gradients in flat buffers."""
            if not self._enabled:
                return
            if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
                return

            named_parameters = dict(self._flow_model.named_parameters())
            for watch_name, parameter in self._get_watch_params().items():
                if not parameter.requires_grad:
                    continue
                stats = {"calls": 0, "sum_sq": 0.0, "abs_max": 0.0}
                self._watch_gradient_stats[watch_name] = stats

                def record_watch(gradient, destination=stats):
                    detached = gradient.detach().float()
                    destination["calls"] += 1
                    destination["sum_sq"] += detached.square().sum().item()
                    destination["abs_max"] = max(
                        destination["abs_max"], detached.abs().max().item()
                    )
                    return gradient

                self._watch_gradient_handles.append(
                    parameter.register_hook(record_watch)
                )

            llm_candidates = sorted(
                (
                    (name, parameter)
                    for name, parameter in named_parameters.items()
                    if parameter.requires_grad
                    and name.startswith("vlm.")
                    and (
                        "lora_" in name
                        or ".language_model.layers." in name
                    )
                ),
                key=lambda item: ("lora_B" not in item[0], item[0]),
            )[:4]
            qwenvit_candidates = sorted(
                (
                    (name, parameter)
                    for name, parameter in named_parameters.items()
                    if parameter.requires_grad
                    and name.startswith("vlm.")
                    and (
                        ".visual.patch_embed." in name
                        or ".visual.blocks." in name
                    )
                ),
                key=lambda item: ("lora_B" not in item[0], item[0]),
            )[:4]
            action_candidates = []
            for name in (
                "action_out_proj.weight",
                "action_expert_layers.0.q_proj.weight",
                "dino_encoder.dino_proj.weight",
            ):
                parameter = named_parameters.get(name)
                if parameter is not None and parameter.requires_grad:
                    action_candidates.append((name, parameter))

            def register(category, name, parameter):
                def record(gradient):
                    detached = gradient.detach().float()
                    stats = self._gradient_stats[category]
                    stats["names"].add(name)
                    stats["calls"] += 1
                    stats["sum_sq"] += detached.square().sum().item()
                    stats["abs_max"] = max(
                        stats["abs_max"], detached.abs().max().item()
                    )
                    return gradient

                self._connectivity_gradient_handles.append(
                    parameter.register_hook(record)
                )

            for name, parameter in llm_candidates:
                register("LLM", name, parameter)
            for name, parameter in qwenvit_candidates:
                register("QwenViT", name, parameter)
            for name, parameter in action_candidates:
                register("action expert", name, parameter)

        def _hook_stats(self, category):
            stats = self._gradient_stats[category]
            return (
                len(stats["names"]),
                int(stats["calls"]),
                float(stats["sum_sq"]) ** 0.5,
                float(stats["abs_max"]),
            )

        def _gradient_connectivity(self):
            llm = self._hook_stats("LLM")
            vit = self._hook_stats("QwenViT")
            expert = self._hook_stats("action expert")

            def category_connected(category, count, gradient_l2):
                if not self._gradient_expected[category]:
                    return True
                return (
                    count > 0
                    and gradient_l2 > 0
                    and gradient_l2 < float("inf")
                )

            connected = all(
                (
                    category_connected("LLM", llm[0], llm[2]),
                    category_connected("QwenViT", vit[0], vit[2]),
                    category_connected(
                        "action expert", expert[0], expert[2]
                    ),
                )
            )
            return connected, llm, vit, expert

        def _print_gradient_connectivity(self, connected, llm, vit, expert):
            llm_n, llm_calls, llm_l2, llm_max = llm
            vit_n, vit_calls, vit_l2, vit_max = vit
            expert_n, expert_calls, expert_l2, expert_max = expert
            print("\n" + "=" * 70)
            print(
                "[GradientConnectivity] cumulative autograd hooks before "
                "optimizer.step"
            )
            print(
                f"  LLM (expected={self._gradient_expected['LLM']}): "
                f"parameters={llm_n}, hook_calls={llm_calls}, "
                f"l2={llm_l2:.6e}, absmax={llm_max:.6e}"
            )
            print(
                "  QwenViT "
                f"(expected={self._gradient_expected['QwenViT']}): "
                f"parameters={vit_n}, hook_calls={vit_calls}, "
                f"l2={vit_l2:.6e}, absmax={vit_max:.6e}"
            )
            print(
                "  action expert "
                f"(expected={self._gradient_expected['action expert']}): "
                f"parameters={expert_n}, hook_calls={expert_calls}, "
                f"l2={expert_l2:.6e}, absmax={expert_max:.6e}"
            )
            print(f"  status: {'OK' if connected else 'BROKEN — missing/non-finite gradient path'}")
            print("=" * 70 + "\n")

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            """Wait for every active mixed-data branch before judging gradients."""
            if not self._enabled or self._gradient_reported:
                return
            if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
                return

            connected, llm, vit, expert = self._gradient_connectivity()
            if not connected:
                if not self._gradient_deferred_reported:
                    print(
                        "[GradientConnectivity] deferred: the batches observed "
                        "so far have not exercised every expected cotrain branch"
                    )
                    self._gradient_deferred_reported = True
                return

            self._print_gradient_connectivity(connected, llm, vit, expert)
            for handle in self._connectivity_gradient_handles:
                handle.remove()
            self._connectivity_gradient_handles = []
            self._gradient_reported = True

        def on_train_end(self, args, state, control, **kwargs):
            if not self._enabled or not self._snapshots:
                return
            if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
                return
            print("\n" + "=" * 70)
            print(f"[ParamSanityCheck] Final report after {state.global_step} steps")
            print("=" * 70)
            if self._gradient_reported:
                connectivity_ok = True
            else:
                connectivity_ok, llm, vit, expert = self._gradient_connectivity()
                self._print_gradient_connectivity(
                    connectivity_ok, llm, vit, expert
                )
            all_ok = connectivity_ok
            for name, snap_before in self._snapshots.items():
                watch = self._get_watch_params()
                if name not in watch:
                    print(f"  {name}: MISSING (module removed?)")
                    all_ok = False
                    continue
                p_now = watch[name].data.detach().float().cpu()
                delta = (p_now - snap_before).norm().item()
                rel_delta = delta / (snap_before.norm().item() + 1e-12)
                changed = delta > 1e-7
                gradient_stats = self._watch_gradient_stats.get(name, {})
                gradient_l2 = float(gradient_stats.get("sum_sq", 0.0)) ** 0.5
                gradient_connected = (
                    int(gradient_stats.get("calls", 0)) > 0
                    and gradient_l2 > 0.0
                    and gradient_l2 < float("inf")
                )
                parameter = watch[name]
                low_precision_parameter = (
                    parameter.dtype in (torch.bfloat16, torch.float16)
                )
                if changed:
                    status = "CHANGED"
                elif gradient_connected and low_precision_parameter:
                    status = (
                        "GRADIENT CONNECTED; NO REPRESENTABLE UPDATE "
                        "IN SHORT BF16 CANARY"
                    )
                else:
                    status = "FROZEN (BUG!)"
                    all_ok = False
                print(f"  {name}: {status}")
                print(f"    before: norm={snap_before.norm().item():.6f}, mean={snap_before.mean().item():.6f}")
                print(f"    after:  norm={p_now.norm().item():.6f}, mean={p_now.mean().item():.6f}")
                print(f"    delta_norm={delta:.6f}, rel_delta={rel_delta:.6f}")
                print(
                    f"    observed_gradient_l2={gradient_l2:.6e}, "
                    f"gradient_calls={gradient_stats.get('calls', 0)}, "
                    f"dtype={parameter.dtype}"
                )
            frozen_watch = self._get_frozen_watch_params()
            print("\n  --- Frozen external VGGT invariant ---")
            for name, snap_before in self._frozen_snapshots.items():
                parameter = frozen_watch.get(name)
                if parameter is None:
                    print(f"  {name}: MISSING")
                    all_ok = False
                    continue
                unchanged = torch.equal(
                    parameter.data.detach().cpu(), snap_before
                )
                print(f"  {name}: {'UNCHANGED' if unchanged else 'CHANGED (BUG!)'}")
                if not unchanged:
                    all_ok = False
            print("\n  --- Trainability inventory ---")
            n_trainable = 0
            for pname, p in self._flow_model.named_parameters():
                if not p.requires_grad:
                    continue
                n_trainable += 1
            print(f"  Total trainable params: {n_trainable}")
            print(f"\n  OVERALL: {'ALL OK' if all_ok else 'ISSUES FOUND — see above'}")
            print("=" * 70 + "\n")
            for handle in self._connectivity_gradient_handles:
                handle.remove()
            self._connectivity_gradient_handles = []
            for handle in self._watch_gradient_handles:
                handle.remove()
            self._watch_gradient_handles = []

    trainer = DeterministicGroupedTrainer(
        model=train_model, processing_class=tokenizer, args=training_args, **data_module
    )
    trainer.add_callback(InvFreqCheckCallback(_check_inv_freq, train_model))
    trainer.add_callback(_SpaVLALRFixCallback())
    if training_args.param_sanity_check and flow_model is not None:
        trainer.add_callback(ParamSanityCheckCallback(flow_model))
        rank0_print("[ParamSanityCheck] Enabled — will snapshot params at step 0 and report at end")
    _check_inv_freq('after Trainer init (post-DeepSpeed)', train_model)

    # Never infer resume from output directory contents. Canary and production
    # outputs may coexist on shared storage; resuming must be an explicit choice.
    resume_ckpt = training_args.resume_from_checkpoint
    if resume_ckpt:
        resume_ckpt = _validate_trusted_checkpoint_path(resume_ckpt)
        rank0_print(f"[resume] Explicit trusted checkpoint requested: {resume_ckpt}")
        trainer.train(resume_from_checkpoint=resume_ckpt)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    if training_args.skip_final_save:
        rank0_print("[smoke] skip_final_save=True: skipping final model and processor save")
    else:
        safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
        processor.save_pretrained(training_args.output_dir)

    # ── Auto Stage 2: switch config and continue training ──
    if model_args.auto_stage2:
        rank0_print("=" * 60)
        rank0_print("Auto Stage 2: switching to ViT LoRA + LLM LoRA")
        rank0_print("=" * 60)

        stage1_dir = training_args.output_dir
        stage2_dir = stage1_dir.rstrip("/") + "_stage2"
        os.makedirs(stage2_dir, exist_ok=True)

        # Unwrap peft if needed
        base_model = model.model if training_args.lora_enable else model

        # Switch model config for Stage 2
        model_args.tune_vit_lora = True
        model_args.tune_mm_mlp = True
        model_args.tune_mm_llm = False  # LLM frozen, LoRA only

        # Inject LLM LoRA if not already enabled
        if not training_args.lora_enable:
            from peft import LoraConfig, get_peft_model, TaskType
            rank0_print("Injecting LLM LoRA for Stage 2")
            lora_config = LoraConfig(
                r=training_args.lora_r or 64,
                lora_alpha=training_args.lora_alpha or 128,
                lora_dropout=training_args.lora_dropout or 0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                bias="none",
                task_type=TaskType.CAUSAL_LM,
            )
            model = get_peft_model(model, lora_config)
            base_model = model.model

        # Re-apply set_model with Stage 2 config (injects ViT LoRA, unfreezes merger, etc.)
        set_model(model_args, base_model)

        # Update training args for Stage 2
        training_args.learning_rate = model_args.stage2_lr
        training_args.num_train_epochs = model_args.stage2_epochs
        training_args.output_dir = stage2_dir
        model.config.use_cache = False

        # Rebuild dataset if stage2_dataset specified
        if model_args.stage2_dataset:
            data_args.dataset_use = model_args.stage2_dataset
            data_module = make_supervised_data_module(processor, data_args=data_args)

        # New trainer with fresh optimizer/scheduler
        trainer = DeterministicGroupedTrainer(
            model=model, processing_class=tokenizer, args=training_args, **data_module
        )
        trainer.train()
        trainer.save_state()

        model.config.use_cache = True
        safe_save_model_for_hf_trainer(trainer=trainer, output_dir=stage2_dir)
        processor.save_pretrained(stage2_dir)


if __name__ == "__main__":
    try:
        train(attn_implementation="flash_attention_2")
    finally:
        # torchrun does not own the process group created through Trainer /
        # DeepSpeed.  Tear it down explicitly so all pending collectives finish
        # before Python destroys the NCCL objects at interpreter shutdown.
        if (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            torch.distributed.destroy_process_group()
