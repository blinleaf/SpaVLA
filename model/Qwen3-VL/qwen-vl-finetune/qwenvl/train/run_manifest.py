"""Reproducibility manifest emitted before SpaVLA training starts."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


MANIFEST_FILENAME = "run_manifest.json"


def write_training_run_manifest(
    *,
    output_dir: str,
    training_args,
    model_args,
    data_args,
    train_dataset,
    eval_dataset=None,
    flow_model=None,
) -> Path:
    """Atomically write the rank-zero training contract."""
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    world_size = int(getattr(training_args, "world_size", 1))
    per_device_batch = int(training_args.per_device_train_batch_size)
    gradient_accumulation = int(training_args.gradient_accumulation_steps)
    runtime_action_config = getattr(flow_model, "action_config", None)
    repeated_diffusion_steps = int(
        getattr(runtime_action_config, "repeated_diffusion_steps", 1)
    )

    def action_value(name: str):
        if runtime_action_config is not None:
            return getattr(runtime_action_config, name)
        return getattr(model_args, name)

    manifest = {
        "schema_version": 3,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run": {
            "name": getattr(training_args, "run_name", None),
            "output_dir": str(output_path),
            "seed": int(training_args.seed),
        },
        "repository": _repository_record(),
        "cluster": {
            "world_size": world_size,
            "expected_nodes": _optional_int(os.environ.get("EXPECTED_NODES")),
            "gpus_per_node": _optional_int(os.environ.get("GPUS_PER_NODE")),
            "per_device_train_batch_size": per_device_batch,
            "gradient_accumulation_steps": gradient_accumulation,
            "global_batch_size": (
                world_size * per_device_batch * gradient_accumulation
            ),
            "flow_draws_per_optimizer_step": (
                world_size
                * per_device_batch
                * gradient_accumulation
                * repeated_diffusion_steps
            ),
            "job_name": os.environ.get("JOB_NAME"),
            "job_id": os.environ.get("JOB_ID"),
        },
        "configs": {
            "data": _file_record(getattr(data_args, "lerobot_data_config", None)),
            "eval_data": _file_record(
                getattr(data_args, "lerobot_eval_data_config", None)
            ),
            "action_expert": _file_record(
                getattr(model_args, "action_expert_config", None)
            ),
            "deepspeed": _file_record(
                os.environ.get("DS_CONFIG")
                or (
                    getattr(training_args, "deepspeed", None)
                    if isinstance(getattr(training_args, "deepspeed", None), str)
                    else None
                )
            ),
        },
        "model_inputs": {
            "stage2_vlm": _path_record(model_args.model_name_or_path),
            "stage3_initialization": _path_record(
                model_args.action_expert_ckpt
            ),
            "stage3_initialization_source": _path_record(
                os.environ.get("SPAVLA_ACTION_CKPT_SOURCE")
            ),
            "reinit_action_expert": bool(model_args.reinit_action_expert),
            "reset_dino_backbone_from_pretrained": bool(
                getattr(
                    model_args,
                    "reset_dino_backbone_from_pretrained",
                    False,
                )
            ),
            "vggt": _path_record(model_args.vggt_model_path),
            "vggt_micro_batch_size": int(
                getattr(model_args, "vggt_micro_batch_size", 1)
            ),
            "vggt_require_single_frame_scenes": bool(
                getattr(model_args, "vggt_require_single_frame_scenes", False)
            ),
            "enable_strict_fastpath": bool(
                getattr(model_args, "enable_strict_fastpath", False)
            ),
            "reuse_vlm_action_kv": bool(
                getattr(model_args, "reuse_vlm_action_kv", False)
            ),
            "compact_action_batch": bool(
                getattr(model_args, "compact_action_batch", False)
            ),
            "numeric_debug_checks": bool(
                getattr(model_args, "numeric_debug_checks", False)
            ),
            "dino": _path_record(model_args.dino_model_path),
        },
        "optimization": {
            "optimizer": str(getattr(training_args, "optim", "adamw_torch")),
            "adam_beta1": float(getattr(training_args, "adam_beta1", 0.9)),
            "adam_beta2": float(getattr(training_args, "adam_beta2", 0.999)),
            "adam_epsilon": float(
                getattr(training_args, "adam_epsilon", 1e-8)
            ),
            "learning_rate": float(training_args.learning_rate),
            "vlm_lr_scale": float(training_args.vlm_lr_scale),
            "llm_lr_scale": float(
                getattr(training_args, "llm_lr_scale", None)
                if getattr(training_args, "llm_lr_scale", None) is not None
                else training_args.vlm_lr_scale
            ),
            "vision_lr_scale": float(
                getattr(training_args, "vision_lr_scale", None)
                if getattr(training_args, "vision_lr_scale", None) is not None
                else training_args.vlm_lr_scale
            ),
            "llm_learning_rate": float(training_args.learning_rate)
            * float(
                getattr(training_args, "llm_lr_scale", None)
                if getattr(training_args, "llm_lr_scale", None) is not None
                else training_args.vlm_lr_scale
            ),
            "vision_learning_rate": float(training_args.learning_rate)
            * float(
                getattr(training_args, "vision_lr_scale", None)
                if getattr(training_args, "vision_lr_scale", None) is not None
                else training_args.vlm_lr_scale
            ),
            "weight_decay": float(training_args.weight_decay),
            "vlm_weight_decay": float(training_args.vlm_weight_decay),
            "warmup_ratio": float(training_args.warmup_ratio),
            "lr_scheduler_type": str(training_args.lr_scheduler_type),
            "max_steps": int(training_args.max_steps),
            "num_train_epochs": float(training_args.num_train_epochs),
            "bf16": bool(training_args.bf16),
            "tf32": bool(training_args.tf32),
        },
        "action_contract": {
            "head_type": str(action_value("action_head_type")),
            "hidden_size": int(action_value("hidden_size"))
            if runtime_action_config is not None
            else int(model_args.action_expert_hidden_size),
            "intermediate_size": int(action_value("intermediate_size"))
            if runtime_action_config is not None
            else int(model_args.action_expert_intermediate_size),
            "n_action_steps": int(action_value("n_action_steps")),
            "action_dim": int(model_args.action_dim),
            "state_dim": int(model_args.state_dim),
            "max_action_dim": int(action_value("max_action_dim")),
            "max_state_dim": int(action_value("max_state_dim")),
            "use_action_state_padding": bool(
                getattr(model_args, "use_action_state_padding", False)
            ),
            "flow_loss_weight": float(action_value("flow_loss_weight")),
            "flow_loss_type": str(action_value("flow_loss_type")),
            "lm_loss_weight": float(action_value("lm_loss_weight")),
            "repeated_diffusion_steps": repeated_diffusion_steps,
            "action_activation_checkpointing": bool(
                getattr(training_args, "gradient_checkpointing", False)
                and str(action_value("action_head_type")) == "lingbot"
                and repeated_diffusion_steps > 1
            ),
            "dino_scene_micro_batch_size": int(
                getattr(
                    runtime_action_config,
                    "dino_scene_micro_batch_size",
                    getattr(model_args, "dino_scene_micro_batch_size", 1),
                )
            ),
            "lm_head_executed": bool(
                float(action_value("lm_loss_weight")) > 0
            ),
            "flow_loss_sample_reduction": (
                "global_active_action_samples_only"
            ),
            "lm_loss_token_reduction": (
                "global_supervised_assistant_tokens_only"
            ),
            "reasoning_action_inference": _reasoning_inference_mode(
                train_dataset
            ),
            "use_ki": bool(action_value("use_ki")),
            "tune_dino": bool(model_args.tune_dino),
            "tune_mm_llm": bool(model_args.tune_mm_llm),
            "tune_mm_vision": bool(
                getattr(model_args, "tune_mm_vision", False)
            ),
            "lora": {
                "enabled": bool(training_args.lora_enable),
                "loaded_then_merged_for_full_llm": bool(
                    getattr(
                        training_args,
                        "merge_loaded_lora_for_full_llm",
                        False,
                    )
                ),
                "source_adapter_merged": bool(
                    getattr(
                        training_args,
                        "loaded_text_lora_merged",
                        False,
                    )
                ),
                "merge_verification": getattr(
                    training_args,
                    "loaded_text_lora_merge_verification",
                    None,
                ),
                "r": int(training_args.lora_r),
                "alpha": int(training_args.lora_alpha),
                "dropout": (
                    float(training_args.lora_dropout or 0.05)
                    if training_args.lora_enable
                    else None
                ),
            },
            "vision_lora": {
                "enabled": bool(
                    getattr(model_args, "tune_vit_lora", False)
                ),
                "loaded_then_merged_for_full_vision": bool(
                    getattr(
                        training_args,
                        "merge_loaded_vit_lora_for_full_vision",
                        False,
                    )
                ),
                "source_adapter_merged": bool(
                    getattr(
                        training_args,
                        "loaded_vision_lora_merged",
                        False,
                    )
                ),
                "layers": int(
                    getattr(model_args, "vit_lora_layers", 6)
                ),
                "r": int(getattr(model_args, "vit_lora_r", 16)),
                "alpha": int(
                    getattr(model_args, "vit_lora_alpha", 32)
                ),
                "target_scope": str(
                    getattr(
                        model_args,
                        "vit_lora_target_scope",
                        "attention",
                    )
                ),
            },
            "connector_trainability": {
                "native_and_deepstack_mergers": bool(
                    getattr(model_args, "tune_mm_mlp", False)
                ),
                "vggt_fusion_connectors": bool(
                    getattr(model_args, "tune_vggt_ca", False)
                ),
            },
        },
        "data_contract": {
            "dataset_use": getattr(data_args, "dataset_use", ""),
            "include_state": _adapter_include_state(train_dataset),
            "dataset_sampling_seed": int(
                getattr(data_args, "dataset_sampling_seed", 0) or 0
            ),
            "max_images": int(getattr(data_args, "max_images", 0) or 0),
            "model_max_length": int(
                getattr(training_args, "model_max_length", 0) or 0
            ),
            "strict_sample_contract": bool(
                getattr(data_args, "strict_sample_contract", False)
            ),
            "sampler": {
                "type": (
                    "spavla_padding_aware_minmax"
                    if bool(getattr(train_dataset, "has_exact_visual_costs", False))
                    else "spavla_image_count_balance"
                ),
                "cost_window_steps": int(
                    getattr(training_args, "sampler_cost_window_steps", 1)
                ),
                "align_declared_exposures": bool(
                    getattr(
                        training_args,
                        "sampler_align_declared_exposures",
                        False,
                    )
                ),
                "materialized_optimizer_batches": (
                    int(training_args.max_steps)
                    if int(getattr(training_args, "max_steps", -1)) > 0
                    else None
                ),
                "exact_visual_costs": bool(
                    getattr(train_dataset, "has_exact_visual_costs", False)
                ),
                "vggt_padding_cost": (
                    "total_frames_per_rank_times_max_aligned_grid_height"
                    if bool(getattr(train_dataset, "has_exact_visual_costs", False))
                    else None
                ),
                "cross_step_policy": (
                    "height_bucket_inactive_rows_action_count_balanced"
                    if int(getattr(training_args, "sampler_cost_window_steps", 1)) > 1
                    else "disabled"
                ),
            },
            "sample_replacement": {
                "attempts": int(
                    getattr(data_args, "sample_replacement_attempts", 0) or 0
                ),
                "abort_rate": float(
                    getattr(data_args, "sample_replacement_abort_rate", 0.0) or 0.0
                ),
                "abort_after_requests_per_worker": int(
                    getattr(data_args, "sample_replacement_abort_after", 0) or 0
                ),
                "scope": "same_source_and_indexed_capability",
                "selection": "deterministic_next_exposure",
            },
            "dataset_id_to_name": {
                str(index): name
                for index, name in enumerate(
                    list(getattr(train_dataset, "dataset_names", []) or [])
                )
            },
            "supervision_routing": _supervision_routing_record(
                train_dataset
            ),
        },
        "datasets": _dataset_records(train_dataset, eval_dataset),
        "launcher_contract": {
            "expected_source_hash": os.environ.get("EXPECTED_SOURCE_HASH"),
            "require_action_only": os.environ.get("REQUIRE_ACTION_ONLY"),
            "require_flow_loss_type": os.environ.get(
                "REQUIRE_FLOW_LOSS_TYPE"
            ),
            "require_full_action_init": os.environ.get(
                "REQUIRE_FULL_ACTION_INIT"
            ),
            "require_repeated_diffusion_steps": os.environ.get(
                "REQUIRE_REPEATED_DIFFUSION_STEPS"
            ),
        },
    }

    # Evaluation must not depend on the training cluster's absolute dataset
    # mount.  Preserve the exact statistics payload next to the manifest and
    # make the runtime contract point at that portable, content-addressed copy.
    _snapshot_dataset_statistics(manifest["datasets"], output_path)

    destination = output_path / MANIFEST_FILENAME
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{MANIFEST_FILENAME}.",
        dir=output_path,
        text=True,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
    return destination


def _snapshot_dataset_statistics(
    dataset_records: dict[str, Any], output_path: Path
) -> None:
    seen_contracts: set[int] = set()

    def snapshot_contract(
        contract: dict,
        *,
        artifact_name: str,
        suffix: str,
        label: str,
    ) -> None:
        identity = id(contract)
        if identity in seen_contracts:
            return
        seen_contracts.add(identity)
        if not contract.get("path"):
            return
        source_path = Path(contract["path"]).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(
                f"runtime {label} payload disappeared before manifest snapshot: "
                f"{source_path}"
            )
        payload = source_path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        expected_digest = contract.get("sha256")
        if expected_digest and digest != expected_digest:
            raise ValueError(
                f"runtime {label} hash changed before manifest snapshot: "
                f"{source_path}: expected {expected_digest}, got {digest}"
            )

        artifact_root = output_path / "artifacts" / artifact_name
        artifact_root.mkdir(parents=True, exist_ok=True)
        destination = artifact_root / f"{digest}{suffix}"
        if destination.is_file():
            existing_digest = hashlib.sha256(destination.read_bytes()).hexdigest()
            if existing_digest != digest:
                raise ValueError(
                    f"{label} artifact hash mismatch: {destination}"
                )
        else:
            fd, temporary_name = tempfile.mkstemp(
                prefix=f".{destination.name}.",
                dir=artifact_root,
            )
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary_name, destination)
            except BaseException:
                try:
                    os.unlink(temporary_name)
                except FileNotFoundError:
                    pass
                raise

        contract["source_path"] = str(source_path)
        contract["path"] = str(destination.relative_to(output_path))
        contract["path_base"] = "run_dir"
        contract["sha256"] = digest

    for adapter_key in ("adapters", "eval_adapters"):
        for adapter in dataset_records.get(adapter_key, []):
            for source_key in ("dataset_sources", "annotation_sources"):
                for source in adapter.get(source_key, []):
                    io_contract = source.get("io_contract", {})
                    stats = io_contract.get("stats")
                    if isinstance(stats, dict):
                        snapshot_contract(
                            stats,
                            artifact_name="dataset_statistics",
                            suffix=".json",
                            label="statistics",
                        )
                    steps = io_contract.get("steps")
                    if isinstance(steps, dict):
                        snapshot_contract(
                            steps,
                            artifact_name="dataset_steps",
                            suffix=".pkl",
                            label="steps cache",
                        )


def _annotation_summaries(dataset) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []

    def visit(value):
        if hasattr(value, "annotation_summaries"):
            summaries.extend(list(value.annotation_summaries))
            return
        for child in getattr(value, "datasets", []):
            visit(child)

    visit(dataset)
    return summaries


def _adapter_include_state(dataset) -> bool | None:
    """Return the uniform realized LeRobot state-conditioning contract."""

    values: set[bool] = set()

    def visit(value):
        if hasattr(value, "include_state"):
            values.add(bool(value.include_state))
            return
        for child in getattr(value, "datasets", []):
            visit(child)

    visit(dataset)
    if not values:
        return None
    if len(values) != 1:
        raise ValueError(
            f"Training adapters disagree on include_state: {sorted(values)}"
        )
    return values.pop()


def _reasoning_inference_mode(dataset) -> str | None:
    modes = {
        summary.get("supervision", {}).get("reasoning_action_inference")
        for summary in _annotation_summaries(dataset)
        if any(int(summary.get("kept_supervision_mode_counts", {}).get(mode, 0)) > 0
               for mode in ("reasoning_action", "qa_then_action"))
        or set(summary.get("possible_supervision_modes", [])).intersection(
            {"reasoning_action", "qa_then_action"})
    }
    modes.discard(None)
    if not modes:
        return None
    if modes != {"generate_then_action"}:
        raise ValueError(
            f"Training sources disagree on reasoning-action inference: {modes}"
        )
    return "generate_then_action"


def _supervision_routing_record(dataset) -> dict[str, Any]:
    """Record the realized, post-filter route allocation in the manifest."""

    totals: dict[str, int] = {}
    sources = []
    for summary in _annotation_summaries(dataset):
        counts = {
            str(mode): int(count)
            for mode, count in summary.get(
                "kept_supervision_mode_counts", {}
            ).items()
        }
        for mode, count in counts.items():
            totals[mode] = totals.get(mode, 0) + count
        sources.append(
            {
                "dataset_name": summary.get("dataset_name"),
                "annotation_sha256": summary.get("source", {}).get("sha256"),
                "mode_counts": counts,
                "reasoning_action_selection": summary.get(
                    "reasoning_action_selection"
                ),
            }
        )
    return {
        "mode_counts": {key: totals[key] for key in sorted(totals)},
        "sources": sources,
        "default_inference_policy_mode": "action_only",
    }


def _dataset_records(dataset, eval_dataset=None) -> dict[str, Any]:
    adapters = []
    json_sources = []

    def visit(value):
        if hasattr(value, "source_summaries"):
            for source in value.source_summaries:
                record = dict(source)
                record["annotation_source"] = _file_record(
                    source.get("annotation_path")
                )
                json_sources.append(record)
            return
        if hasattr(value, "annotation_summaries"):
            mixture_groups = list(
                getattr(value, "mixture_sampling_groups", []) or []
            )
            if mixture_groups:
                total_weight = sum(float(group["weight"]) for group in mixture_groups)
                mixture_sampling = {
                    "strategy": "exact_dataset_weighted_oversample",
                    "groups": [
                        {
                            **dict(group),
                            "probability": float(group["weight"]) / total_weight,
                        }
                        for group in mixture_groups
                    ],
                }
            else:
                mixture_sampling = None
            adapters.append(
                {
                    "dataset_names": list(getattr(value, "dataset_names", [])),
                    "data_config_path": getattr(value, "data_config_path", None),
                    "dataset_sources": list(
                        getattr(value, "dataset_summaries", [])
                    ),
                    "annotation_sources": list(value.annotation_summaries),
                    "mixture_sampling": mixture_sampling,
                    "num_samples": len(value),
                }
            )
            return
        for child in getattr(value, "datasets", []):
            visit(child)

    visit(dataset)
    record = {
        "adapters": adapters,
        "json_sources": json_sources,
        "total_training_samples": len(dataset),
    }
    outer_groups = list(
        getattr(dataset, "mixture_sampling_groups", []) or []
    )
    if outer_groups:
        total_weight = sum(float(group["weight"]) for group in outer_groups)
        record["training_mixture"] = {
            "groups": [
                {
                    **dict(group),
                    "probability": float(group["weight"]) / total_weight,
                }
                for group in outer_groups
            ]
        }
    if eval_dataset is not None:
        eval_record = _dataset_records(eval_dataset)
        record["eval_adapters"] = eval_record["adapters"]
        record["eval_json_sources"] = eval_record["json_sources"]
        record["total_eval_samples"] = len(eval_dataset)
        record["heldout_disjointness"] = getattr(
            eval_dataset, "heldout_disjointness", None
        )
    return record


def _file_record(value: Any) -> dict[str, Any] | None:
    if not value or not isinstance(value, (str, os.PathLike)):
        return None
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        return {"path": str(path), "exists": False}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": str(path),
        "exists": True,
        "size_bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def _path_record(value: Any) -> dict[str, Any] | None:
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    return {"path": str(path), "exists": path.exists()}


def _repository_record() -> dict[str, Any]:
    source_root = Path(__file__).resolve().parents[2]
    try:
        repo_root = _git(source_root, "rev-parse", "--show-toplevel")
        return {
            "root": repo_root,
            "commit": _git(repo_root, "rev-parse", "HEAD"),
            "branch": _git(repo_root, "branch", "--show-current"),
            "dirty": bool(
                _git(repo_root, "status", "--porcelain", "--untracked-files=no")
            ),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"root": str(source_root), "git_available": False}


def _git(workdir: str | Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=workdir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _optional_int(value: str | None) -> int | None:
    return int(value) if value not in (None, "") else None
