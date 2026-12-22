"""Factory function to create LeRobot datasets for SpaVLA training.

Usage:
    from qwenvl.data.lerobot import make_lerobot_dataset
    ds = make_lerobot_dataset(yaml_cfg, processor, data_args, model_args)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path

import yaml

from qwenvl.data.lerobot.adapter import LeRobotSpaVLADataset
from qwenvl.data.lerobot.ann_dataset import AnnotatedLeRobotDataset
from qwenvl.data.lerobot.config import (
    ROBOT_TYPE_CONFIG_MAP,
    get_data_config,
    make_data_config_from_yaml,
)
from qwenvl.data.lerobot.datasets import LeRobotSingleDataset
from qwenvl.data.lerobot.embodiment_tags import EmbodimentTag
from qwenvl.data.lerobot.spatial_dataset import SpatialInstructionDataset
from qwenvl.data.lerobot.supervision import (
    ACTION_HORIZON_FRAME_END,
    ACTION_ONLY,
    LEGACY_JOINT,
    AnnotationSupervision,
)

logger = logging.getLogger(__name__)


def _load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _declared_deferred_source_summaries(
    supervision_cfg: dict,
    *,
    ann_root_dir: Path,
    dataset_name: str,
) -> list[dict]:
    """Validate and retain metadata for annotations withheld from this run."""
    summaries = []
    deferred_task_types = {
        int(value) for value in supervision_cfg.get("deferred_task_types", [])
    }
    for source_index, source in enumerate(
        supervision_cfg.get("deferred_sources", [])
    ):
        if not isinstance(source, dict):
            raise TypeError(
                f"Dataset '{dataset_name}' deferred_sources[{source_index}] "
                "must be a mapping"
            )
        relative_path = source.get("ann_jsonl")
        declared_sha256 = str(source.get("sha256", "")).lower()
        raw_counts = source.get("task_type_counts")
        if not relative_path:
            raise ValueError(
                f"Dataset '{dataset_name}' deferred source is missing ann_jsonl"
            )
        if re.fullmatch(r"[0-9a-f]{64}", declared_sha256) is None:
            raise ValueError(
                f"Dataset '{dataset_name}' deferred source {relative_path!r} "
                "must declare a 64-character sha256"
            )
        if not isinstance(raw_counts, dict) or not raw_counts:
            raise ValueError(
                f"Dataset '{dataset_name}' deferred source {relative_path!r} "
                "must declare task_type_counts"
            )
        counts = {str(int(key)): int(value) for key, value in raw_counts.items()}
        if any(value < 0 for value in counts.values()):
            raise ValueError(
                f"Dataset '{dataset_name}' deferred source contains a negative count"
            )
        count_types = {int(key) for key in counts}
        if not count_types.issubset(deferred_task_types):
            raise ValueError(
                f"Dataset '{dataset_name}' deferred source declares task types "
                f"{sorted(count_types - deferred_task_types)} that are not deferred"
            )

        source_path = (ann_root_dir / str(relative_path)).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Declared deferred annotation source does not exist: {source_path}"
            )
        summaries.append(
            {
                "source": {
                    "path": str(source_path),
                    "declared_sha256": declared_sha256,
                    "size_bytes": source_path.stat().st_size,
                },
                "task_type_counts": dict(
                    sorted(counts.items(), key=lambda item: int(item[0]))
                ),
                "purpose": str(source.get("purpose", "future_cotrain")),
                "sampled_in_current_run": False,
            }
        )
    return summaries


def _load_annotation_generation_manifest(
    relative_path: str,
    *,
    ann_root_dir: Path,
    annotation_sha256: str,
    annotation_size_bytes: int,
    annotation_rows: int,
    n_action_steps: int,
    dataset_name: str,
    reasoning_text_contract: str | None = None,
) -> dict:
    """Load and cross-check provenance for a generated reasoning JSONL."""
    manifest_path = (ann_root_dir / relative_path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Dataset '{dataset_name}' annotation manifest does not exist: "
            f"{manifest_path}"
        )
    payload = manifest_path.read_bytes()
    manifest = json.loads(payload)
    if manifest.get("schema_version") != 1:
        raise ValueError(
            f"Dataset '{dataset_name}' annotation manifest schema_version="
            f"{manifest.get('schema_version')!r}, expected 1"
        )
    output = manifest.get("output", {})
    expected_output = {
        "sha256": annotation_sha256,
        "size_bytes": int(annotation_size_bytes),
        "rows": int(annotation_rows),
    }
    for key, expected in expected_output.items():
        if output.get(key) != expected:
            raise ValueError(
                f"Dataset '{dataset_name}' annotation manifest output.{key}="
                f"{output.get(key)!r} does not match loaded JSONL {expected!r}"
            )
    horizon = manifest.get("horizon_contract", {})
    expected_indices = list(range(int(n_action_steps)))
    expected_horizon = {
        "action_chunk_size": int(n_action_steps),
        "action_indices": expected_indices,
        "goal_frame_offset": int(n_action_steps),
        "frame_end_semantics": ACTION_HORIZON_FRAME_END,
    }
    for key, expected in expected_horizon.items():
        if horizon.get(key) != expected:
            raise ValueError(
                f"Dataset '{dataset_name}' annotation manifest horizon_contract."
                f"{key}={horizon.get(key)!r}, expected {expected!r}"
            )
    prompt_answer_contract = manifest.get("prompt_answer_contract")
    if reasoning_text_contract is not None:
        if not isinstance(prompt_answer_contract, dict):
            raise ValueError(
                f"Dataset '{dataset_name}' requires reasoning_text_contract="
                f"{reasoning_text_contract!r}, but its annotation manifest has "
                "no prompt_answer_contract"
            )
        if prompt_answer_contract.get("id") != reasoning_text_contract:
            raise ValueError(
                f"Dataset '{dataset_name}' annotation manifest "
                f"prompt_answer_contract.id={prompt_answer_contract.get('id')!r}, "
                f"expected {reasoning_text_contract!r}"
            )
    return {
        "path": str(manifest_path),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "generator": manifest.get("generator"),
        "source": manifest.get("source"),
        "output": output,
        "horizon_contract": horizon,
        "prompt_answer_contract": prompt_answer_contract,
        "filtering": manifest.get("filtering"),
        "audit": manifest.get("audit"),
    }


def _dataset_io_contract(
    *,
    dataset_path: Path,
    ds_cfg: dict,
    root_cfg: dict,
    lerobot_dataset: LeRobotSingleDataset,
) -> dict:
    custom_config = ds_cfg.get("custom_config", {})
    action_keys = list(custom_config.get("action_keys", []))
    normalization_modes = dict(custom_config.get("normalization_modes", {}))
    required_stat_names = set()
    for key in action_keys:
        mode = normalization_modes.get(key)
        if mode == "q99":
            required_stat_names.update(("q01", "q99"))
        elif mode == "min_max":
            required_stat_names.update(("min", "max"))
        elif mode == "mean_std":
            required_stat_names.update(("mean", "std"))

    # Record the exact, post-cache statistics used by the runtime dataset.
    # Reading meta/stats.json here is incorrect for legacy OXE exports: raw
    # Bridge's file has min/max but no q01/q99, while the loader normalizes from
    # a current-format stats_gr00t cache.
    runtime_action_stats = lerobot_dataset.metadata.statistics.action
    action_stat_arrays: dict[str, list] = {}
    for stat_name in sorted(required_stat_names):
        values = []
        for action_key in action_keys:
            subkey = action_key.removeprefix("action.")
            if subkey not in runtime_action_stats:
                raise ValueError(
                    f"Runtime statistics are missing action key {action_key}"
                )
            raw_value = getattr(runtime_action_stats[subkey], stat_name)
            if hasattr(raw_value, "tolist"):
                raw_value = raw_value.tolist()
            if not isinstance(raw_value, list):
                raw_value = [raw_value]
            values.extend(raw_value)
        action_stat_arrays[stat_name] = values

    stats_record = dict(lerobot_dataset.stats_provenance)
    stats_record["action"] = action_stat_arrays
    return {
        "video_keys": list(custom_config.get("video_keys", [])),
        "state_keys": list(custom_config.get("state_keys", [])),
        "action_keys": action_keys,
        "normalization_modes": normalization_modes,
        "action_indices": list(ds_cfg.get("action_indices", [])),
        "state_indices": list(ds_cfg.get("state_indices", [])),
        "action_mode": root_cfg.get("action_mode", "abs"),
        "include_state": bool(root_cfg.get("include_state", True)),
        "stats": stats_record,
        "steps": dict(getattr(lerobot_dataset, "steps_provenance", {})),
        "action_semantics": dict(
            ds_cfg.get(
                "action_semantics",
                root_cfg.get("action_semantics", {}),
            )
        ),
        "dataset_alias_provenance": dict(
            ds_cfg.get("dataset_alias_provenance", {})
        ),
    }


def _annotated_sample_image_counts(dataset, n_cameras: int) -> list[int]:
    """Return the exact image count produced for every annotation row."""
    counts = []
    for sample_idx, task_type in enumerate(dataset._task_types):
        if int(task_type) in (2, 3):
            selected_view = int(dataset._selected_view_indices[sample_idx])
            counts.append(2 if selected_view >= 0 else 2 * int(n_cameras))
        else:
            counts.append(int(n_cameras))
    return counts


def _camera_grid_heights(dataset_path: Path, video_keys: list[str]) -> list[int]:
    """Resolve exact aligned VGGT heights from immutable LeRobot metadata."""

    # Import lazily: data_processor imports this factory only when constructing
    # robot data, while adapter itself imports data_processor constants.
    from qwenvl.data.data_processor import aligned_image_grid_hw

    info = json.loads((dataset_path / "meta" / "info.json").read_text())
    modality = json.loads((dataset_path / "meta" / "modality.json").read_text())
    video_meta = modality.get("video", {})
    heights = []
    for configured_key in video_keys:
        short_key = str(configured_key).removeprefix("video.")
        mapping = video_meta.get(short_key) or video_meta.get(configured_key)
        if mapping is None:
            raise ValueError(
                f"LeRobot modality metadata has no camera {configured_key!r}: "
                f"{dataset_path}"
            )
        original_key = mapping.get("original_key") or configured_key
        feature = info.get("features", {}).get(original_key)
        if feature is None:
            raise ValueError(
                f"LeRobot info metadata has no video feature {original_key!r}: "
                f"{dataset_path}"
            )
        names = list(feature.get("names", []))
        shape = list(feature.get("shape", []))
        try:
            width = int(shape[names.index("width")])
            height = int(shape[names.index("height")])
        except (ValueError, IndexError) as exc:
            raise ValueError(
                f"invalid video shape metadata for {original_key!r}: "
                f"names={names}, shape={shape}"
            ) from exc
        grid_height, _ = aligned_image_grid_hw(width, height)
        heights.append(int(grid_height))
    if not heights:
        raise ValueError(f"dataset has no configured video cameras: {dataset_path}")
    return heights


def _annotated_sample_visual_costs(
    dataset, camera_grid_heights: list[int]
) -> tuple[list[int], list[int]]:
    """Return exact per-row max/summed grid height for annotated robot rows."""

    max_heights = []
    summed_heights = []
    for sample_idx, task_type in enumerate(dataset._task_types):
        if int(task_type) in (2, 3):
            selected_view = int(dataset._selected_view_indices[sample_idx])
            if selected_view >= 0:
                if selected_view >= len(camera_grid_heights):
                    raise ValueError(
                        f"selected camera {selected_view} is outside "
                        f"{len(camera_grid_heights)} configured views"
                    )
                heights = [camera_grid_heights[selected_view]] * 2
            else:
                heights = camera_grid_heights * 2
        else:
            heights = camera_grid_heights
        max_heights.append(max(heights))
        summed_heights.append(sum(heights))
    return max_heights, summed_heights


def _annotated_sample_text_costs(dataset) -> list[int]:
    """Deterministic per-row text estimate for sampler tie-breaking."""
    if isinstance(dataset, SpatialInstructionDataset):
        return dataset.text_costs
    prompts = getattr(dataset, "_prompts", None)
    if prompts is None:
        return [50] * len(dataset)
    answers = getattr(dataset, "_answers", None)
    if answers is None:
        answers = [None] * len(prompts)
    costs = []
    for prompt, answer in zip(prompts, answers):
        text = f"{prompt or ''}\n{answer or ''}".replace("<image>", "")
        pieces = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
        costs.append(max(8, len(pieces) + 8))
    return costs


def make_lerobot_dataset(
    data_cfg: dict | str,
    processor,
    data_args,
    action_expert: bool = True,
    max_action_dim: int = 32,
    max_state_dim: int = 32,
    n_action_steps: int = 16,
) -> LeRobotSpaVLADataset:
    """Create a LeRobot dataset wrapped for SpaVLA training.

    Args:
        data_cfg: YAML config dict or path to YAML file.
        processor: Qwen3-VL AutoProcessor.
        data_args: DataArguments.
        action_expert: Whether to include action/state data.
        max_action_dim: Padded max action dimension.
        max_state_dim: Padded max state dimension.
        n_action_steps: Number of action prediction steps.

    Returns:
        LeRobotSpaVLADataset ready for training.
    """
    data_config_path = None
    if isinstance(data_cfg, str):
        data_config_path = str(Path(data_cfg).expanduser().resolve())
        data_cfg = _load_yaml(data_cfg)

    # Cluster launchers may override storage roots without rewriting tracked
    # YAML. The YAML values remain the local/legacy defaults.
    data_root_dir = Path(
        os.environ.get("SPAVLA_DATA_ROOT", data_cfg["data_root_dir"])
    )
    ann_root_value = os.environ.get(
        "SPAVLA_ANN_ROOT",
        data_cfg.get("ann_root_dir", ""),
    )
    ann_root_dir = Path(ann_root_value) if ann_root_value else None
    datasets_cfg = data_cfg.get("datasets", [])
    video_backend = data_cfg.get("video_backend", "decord")
    conversation_template = data_cfg.get(
        "conversation_template",
        "You are a robot. Execute the task: {lang}",
    )
    include_state = data_cfg.get("include_state", True)
    action_assistant_text = data_cfg.get("action_assistant_text", "OK")
    has_annotated_dataset = any(ds.get("ann_jsonl") for ds in datasets_cfg)
    legacy_global_keys = {
        key for key in ("drop_annotation_answer", "action_assistant_text")
        if key in data_cfg
    }
    if has_annotated_dataset and legacy_global_keys:
        raise ValueError(
            "Annotation-backed datasets must use a per-dataset "
            "'annotation_supervision' block. Remove ambiguous global key(s): "
            f"{sorted(legacy_global_keys)}"
        )
    validated_protocols = {}
    for ds_index, ds_cfg in enumerate(datasets_cfg):
        if "spatial_instruction" in ds_cfg:
            spatial_cfg = ds_cfg["spatial_instruction"]
            if not isinstance(spatial_cfg, dict) or not spatial_cfg.get("episode_jsonl"):
                raise ValueError("spatial_instruction requires an episode_jsonl mapping")
            unknown_keys = set(spatial_cfg) - {"episode_jsonl", "probabilities", "seed", "episode_partition", "window_repeats"}
            if unknown_keys:
                raise ValueError(f"Unsupported spatial_instruction keys: {sorted(unknown_keys)}")
            if ds_cfg.get("ann_jsonl") or ds_cfg.get("annotation_supervision"):
                raise ValueError("spatial_instruction cannot be combined with legacy annotations")
            if conversation_template != "{lang}":
                raise ValueError("spatial_instruction requires conversation_template: '{lang}'")
        if not ds_cfg.get("ann_jsonl"):
            continue
        protocol = AnnotationSupervision.from_config(
            ds_cfg.get("annotation_supervision"),
            dataset_name=ds_cfg["name"],
        )
        if protocol.mode == LEGACY_JOINT:
            config_name = Path(data_config_path).name if data_config_path else ""
            if "legacy_joint_ablation" not in config_name:
                raise ValueError(
                    "legacy_joint supervision is restricted to a data config "
                    "explicitly named '*legacy_joint_ablation*.yaml'"
                )
            logger.warning(
                "PRIVILEGED-CONDITIONING ABLATION enabled for dataset %s",
                ds_cfg["name"],
            )
        validated_protocols[ds_index] = protocol

    # Build individual LeRobotSingleDataset instances
    lerobot_datasets = []
    dataset_names = []  # for per-dataset loss logging
    dataset_n_cameras = []  # number of cameras per sub-dataset (for length grouping)
    dataset_camera_grid_heights = []
    annotation_summaries = []
    dataset_summaries = []
    dataset_sampling_weights = []
    dataset_target_exposures = []
    for ds_idx, ds_cfg in enumerate(datasets_cfg):
        ds_name = ds_cfg["name"]
        dataset_names.append(ds_cfg.get("sampling_name", ds_name))
        raw_sampling_weight = ds_cfg.get("sampling_weight")
        if raw_sampling_weight is None:
            dataset_sampling_weights.append(None)
        else:
            try:
                sampling_weight = float(raw_sampling_weight)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Dataset '{ds_name}' sampling_weight must be numeric"
                ) from exc
            if not math.isfinite(sampling_weight) or sampling_weight <= 0:
                raise ValueError(
                    f"Dataset '{ds_name}' sampling_weight must be finite and "
                    f"positive, got {raw_sampling_weight!r}"
                )
            dataset_sampling_weights.append(sampling_weight)
        raw_target_exposures = ds_cfg.get("target_exposures")
        if raw_target_exposures is None:
            dataset_target_exposures.append(None)
        else:
            if isinstance(raw_target_exposures, bool):
                raise ValueError(
                    f"Dataset '{ds_name}' target_exposures must be a positive integer"
                )
            try:
                target_exposures = int(raw_target_exposures)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Dataset '{ds_name}' target_exposures must be a positive integer"
                ) from exc
            if target_exposures <= 0 or target_exposures != raw_target_exposures:
                raise ValueError(
                    f"Dataset '{ds_name}' target_exposures must be a positive "
                    f"integer, got {raw_target_exposures!r}"
                )
            dataset_target_exposures.append(target_exposures)
        robot_type = ds_cfg.get("robot_type", "generic")
        dataset_path = data_root_dir / ds_name

        # Get or build data config
        if "custom_config" in ds_cfg:
            data_config = make_data_config_from_yaml(ds_cfg["custom_config"])
        elif robot_type in ROBOT_TYPE_CONFIG_MAP:
            data_config = get_data_config(robot_type)
        else:
            raise ValueError(
                f"Unknown robot_type '{robot_type}' for dataset '{ds_name}'. "
                f"Provide a custom_config or use one of: {list(ROBOT_TYPE_CONFIG_MAP.keys())}"
            )

        # Override action/state indices from YAML if provided
        if "action_indices" in ds_cfg:
            data_config.action_indices = ds_cfg["action_indices"]
        if "state_indices" in ds_cfg:
            data_config.state_indices = ds_cfg["state_indices"]
        if "observation_indices" in ds_cfg:
            data_config.observation_indices = ds_cfg["observation_indices"]

        if ds_cfg.get("spatial_instruction"):
            if not 1 <= len(data_config.video_keys) <= 3 or list(data_config.observation_indices) != [0]:
                raise ValueError("spatial_instruction requires 1--3 cameras and observation_indices: [0]")

        if ds_cfg.get("ann_jsonl") or ds_cfg.get("spatial_instruction"):
            configured_action_indices = list(data_config.action_indices)
            expected_action_indices = list(range(int(n_action_steps)))
            if configured_action_indices != expected_action_indices:
                raise ValueError(
                    f"Annotated dataset '{ds_name}' action_indices="
                    f"{configured_action_indices} do not match the action expert "
                    f"chunk_size/n_action_steps={n_action_steps}. Expected "
                    f"{expected_action_indices}; the adapter must not silently "
                    "truncate or pad a differently sized action target."
                )

        modality_configs = data_config.modality_config()
        dataset_n_cameras.append(len(data_config.video_keys))
        camera_heights = _camera_grid_heights(dataset_path, data_config.video_keys)
        dataset_camera_grid_heights.append(camera_heights)
        transforms = data_config.transform()

        # Resolve embodiment tag
        from qwenvl.data.lerobot.embodiment_tags import ROBOT_TYPE_TO_EMBODIMENT_TAG
        embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG.get(
            robot_type, EmbodimentTag.NEW_EMBODIMENT
        )

        # Merge per-dataset overrides into a data_cfg dict for LeRobotSingleDataset
        steps_cache = ds_cfg.get("steps_cache")
        configured_delete_pause = ds_cfg.get(
            "delete_pause_frame",
            data_cfg.get("delete_pause_frame"),
        )
        if configured_delete_pause is None and steps_cache is not None:
            configured_delete_pause = steps_cache.get("delete_pause_frame")
        delete_pause_frame = bool(configured_delete_pause or False)
        if (
            steps_cache is not None
            and "delete_pause_frame" in steps_cache
            and bool(steps_cache["delete_pause_frame"]) != delete_pause_frame
        ):
            raise ValueError(
                f"Dataset '{ds_name}' delete_pause_frame disagrees with its "
                "steps_cache contract"
            )

        per_ds_cfg = {
            "lerobot_version": data_cfg.get("lerobot_version", "v2.0"),
            "action_mode": data_cfg.get("action_mode", "abs"),
            "action_mode_apply_keys": data_cfg.get("action_mode_apply_keys"),
            "action_mode_state_map": data_cfg.get("action_mode_state_map"),
            "include_state": include_state,
            "delete_pause_frame": delete_pause_frame,
            "steps_cache": steps_cache,
        }

        base_lerobot_ds = LeRobotSingleDataset(
            dataset_path=dataset_path,
            modality_configs=modality_configs,
            embodiment_tag=embodiment_tag,
            video_backend=video_backend,
            transforms=transforms,
            delete_pause_frame=delete_pause_frame,
            data_cfg=per_ds_cfg,
        )
        lerobot_ds = base_lerobot_ds
        dataset_contract = _dataset_io_contract(
            dataset_path=dataset_path,
            ds_cfg=ds_cfg,
            root_cfg=data_cfg,
            lerobot_dataset=base_lerobot_ds,
        )
        dataset_summaries.append(
            {
                "dataset_name": ds_name,
                "dataset_path": str(dataset_path.resolve()),
                "num_samples": len(base_lerobot_ds),
                "io_contract": dataset_contract,
                "aligned_vggt_grid_heights": camera_heights,
            }
        )

        # Wrap with annotation-driven dataset if ann_jsonl is specified
        ann_jsonl = ds_cfg.get("ann_jsonl")
        if ann_jsonl:
            if ann_root_dir is None:
                raise ValueError(
                    f"Dataset '{ds_name}' specifies ann_jsonl but no ann_root_dir in config"
                )
            ann_path = ann_root_dir / ann_jsonl
            lerobot_ds = AnnotatedLeRobotDataset(
                ann_jsonl_path=ann_path,
                lerobot_dataset=lerobot_ds,
                n_action_steps=n_action_steps,
                annotation_supervision=validated_protocols[ds_idx],
                dataset_name=ds_name,
            )
            summary = dict(lerobot_ds.annotation_summary)
            summary["dataset_name"] = ds_name
            summary["dataset_path"] = str(dataset_path.resolve())
            summary["io_contract"] = dataset_contract
            annotation_manifest = ds_cfg.get("ann_manifest")
            if annotation_manifest:
                summary["generation_manifest"] = (
                    _load_annotation_generation_manifest(
                        str(annotation_manifest),
                        ann_root_dir=ann_root_dir,
                        annotation_sha256=summary["source"]["sha256"],
                        annotation_size_bytes=summary["source"]["size_bytes"],
                        annotation_rows=summary["source"]["nonempty_lines"],
                        n_action_steps=n_action_steps,
                        dataset_name=ds_name,
                        reasoning_text_contract=(
                            validated_protocols[ds_idx].reasoning_text_contract
                        ),
                    )
                )
            deferred_sources = _declared_deferred_source_summaries(
                ds_cfg["annotation_supervision"],
                ann_root_dir=ann_root_dir,
                dataset_name=ds_name,
            )
            if validated_protocols[ds_idx].mode == ACTION_ONLY:
                declared_types = {
                    int(task_type)
                    for source in deferred_sources
                    for task_type in source["task_type_counts"]
                }
                if not {2, 3}.issubset(declared_types):
                    raise ValueError(
                        f"Dataset '{ds_name}' action_only protocol must preserve "
                        "auditable deferred_sources counts for task types 2 and 3"
                    )
            summary["declared_deferred_sources"] = deferred_sources
            annotation_summaries.append(summary)

        spatial_cfg = ds_cfg.get("spatial_instruction")
        if spatial_cfg:
            if ann_root_dir is None:
                raise ValueError("spatial_instruction requires ann_root_dir")
            lerobot_ds = SpatialInstructionDataset(
                episode_jsonl=ann_root_dir / spatial_cfg["episode_jsonl"],
                lerobot_dataset=base_lerobot_ds,
                n_action_steps=n_action_steps,
                probabilities=spatial_cfg.get("probabilities", [0.30, 0.70]),
                seed=spatial_cfg.get("seed", 42),
                episode_partition=spatial_cfg.get("episode_partition", "annotated"),
                window_repeats=spatial_cfg.get("window_repeats", 1),
                camera_keys=[key.removeprefix("video.") for key in data_config.video_keys],
            )
            summary = dict(lerobot_ds.annotation_summary)
            summary.update(dataset_name=ds_name, dataset_path=str(dataset_path.resolve()),
                           io_contract=dataset_contract)
            annotation_summaries.append(summary)
            dataset_summaries[-1]["num_samples"] = len(lerobot_ds)
        lerobot_datasets.append(lerobot_ds)

    configured_sampling_weights = [
        weight is not None for weight in dataset_sampling_weights
    ]
    if any(configured_sampling_weights) and not all(configured_sampling_weights):
        missing = [
            dataset_names[index]
            for index, configured in enumerate(configured_sampling_weights)
            if not configured
        ]
        raise ValueError(
            "sampling_weight must be set on every dataset or none; missing for "
            f"{missing}"
        )
    realized_sampling_weights = (
        [float(weight) for weight in dataset_sampling_weights]
        if all(configured_sampling_weights)
        else None
    )
    configured_targets = [value is not None for value in dataset_target_exposures]
    if any(configured_targets) and not all(configured_targets):
        missing = [
            dataset_names[index]
            for index, configured in enumerate(configured_targets)
            if not configured
        ]
        raise ValueError(
            "target_exposures must be set on every dataset or none; missing for "
            f"{missing}"
        )
    realized_target_exposures = (
        [int(value) for value in dataset_target_exposures]
        if all(configured_targets)
        else None
    )

    # If multiple datasets, use ConcatDataset. Dataset-level reweighting is
    # performed by SpaVLABalancedSampler so dataset_id and raw sample indices
    # remain stable and auditable.
    if len(lerobot_datasets) == 1:
        inner_dataset = lerobot_datasets[0]
    else:
        from torch.utils.data import ConcatDataset
        inner_dataset = ConcatDataset(lerobot_datasets)

    # Wrap with SpaVLA adapter
    # Build per-sample image counts for length-grouped sampling
    # Type-2/3 have current+goal; selected-view rows use one camera while
    # unselected rows use every configured camera at both timestamps.
    per_sample_n_images = []
    per_sample_text_costs = []
    per_sample_max_grid_heights = []
    per_sample_grid_height_sums = []
    for ds, n_cam, camera_heights in zip(
        lerobot_datasets, dataset_n_cameras, dataset_camera_grid_heights
    ):
        if hasattr(ds, '_task_types'):
            # AnnotatedLeRobotDataset: selected-view type-2/3 samples contain
            # exactly current+goal for one camera, not 2*n_cam images.  This
            # count controls length grouping and must match __getitem__.
            per_sample_n_images.extend(
                _annotated_sample_image_counts(ds, n_cam)
            )
            max_heights, summed_heights = _annotated_sample_visual_costs(
                ds, camera_heights
            )
            per_sample_max_grid_heights.extend(max_heights)
            per_sample_grid_height_sums.extend(summed_heights)
        else:
            per_sample_n_images.extend([n_cam] * len(ds))
            per_sample_max_grid_heights.extend([max(camera_heights)] * len(ds))
            per_sample_grid_height_sums.extend(
                [sum(camera_heights)] * len(ds)
            )
        per_sample_text_costs.extend(_annotated_sample_text_costs(ds))

    adapter = LeRobotSpaVLADataset(
        lerobot_dataset=inner_dataset,
        processor=processor,
        data_args=data_args,
        action_expert=action_expert,
        max_action_dim=max_action_dim,
        max_state_dim=max_state_dim,
        n_action_steps=n_action_steps,
        conversation_template=conversation_template,
        dataset_names=dataset_names,
        per_sample_n_cameras=per_sample_n_images,
        per_sample_text_costs=per_sample_text_costs,
        per_sample_max_grid_heights=per_sample_max_grid_heights,
        per_sample_grid_height_sums=per_sample_grid_height_sums,
        action_assistant_text=action_assistant_text,
        annotation_summaries=annotation_summaries,
        dataset_summaries=dataset_summaries,
        dataset_sampling_weights=realized_sampling_weights,
        dataset_target_exposures=realized_target_exposures,
        data_config_path=data_config_path,
    )
    # Keep the realized state-conditioning choice on the runtime dataset so
    # run manifests can audit plain (non-annotation-backed) LeRobot training.
    # Without this, a no-state run was indistinguishable from a stateful run in
    # the manifest even though both retain the same checkpoint projection size.
    adapter.include_state = bool(include_state)

    logger.info(
        f"Created LeRobot dataset: {len(adapter)} samples, "
        f"{len(lerobot_datasets)} sub-dataset(s), "
        f"{len(dataset_summaries)} manifested dataset source(s), "
        f"{len(annotation_summaries)} annotation source(s), "
        f"sampling_weights={realized_sampling_weights}, "
        f"target_exposures={realized_target_exposures}, "
        f"plain_action_assistant_text={action_assistant_text!r}"
    )
    return adapter
