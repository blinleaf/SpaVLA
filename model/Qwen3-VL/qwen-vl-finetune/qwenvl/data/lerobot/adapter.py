"""LeRobot → SpaVLA adapter dataset.

Wraps a gr00t_lerobot dataset (LeRobotSingleDataset / LeRobotMixtureDataset)
and produces training dicts identical to LazySupervisedDataset.__getitem__,
so the existing DataCollator and FlowMatchingWithExpert work unchanged.
"""

from __future__ import annotations

import bisect
import logging
import math
import time
import traceback
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

from qwenvl.data.lerobot.action_inputs import (
    build_action_messages,
    build_action_model_inputs,
)
from qwenvl.data.lerobot.supervision import (
    ACTION_ONLY,
    INVERSE_DYNAMICS_JOINT,
    LEGACY_JOINT,
    PLAIN_ACTION_MODE_ID,
    QA_THEN_ACTION,
    REASONING_ACTION,
    REASONING_ONLY,
    SUPERVISION_MODE_IDS,
    SUPERVISION_MODES_BY_ID,
    SupervisionContractError,
)
from qwenvl.data.data_processor import IGNORE_INDEX
from qwenvl.model.action_dimensions import ActionDimensionError

logger = logging.getLogger(__name__)


class LeRobotSpaVLADataset(Dataset):
    """Adapter: LeRobot dataset → SpaVLA training format."""

    def __init__(
        self,
        lerobot_dataset,
        processor,
        data_args,
        action_expert: bool = True,
        max_action_dim: int = 32,
        max_state_dim: int = 32,
        n_action_steps: int = 16,
        conversation_template: str = "Predict the robot action.",
        dataset_names: Optional[List[str]] = None,
        per_sample_n_cameras: Optional[List[int]] = None,
        per_sample_text_costs: Optional[List[int]] = None,
        per_sample_max_grid_heights: Optional[List[int]] = None,
        per_sample_grid_height_sums: Optional[List[int]] = None,
        action_assistant_text: str = "OK",
        annotation_summaries: Optional[List[dict]] = None,
        dataset_summaries: Optional[List[dict]] = None,
        dataset_sampling_weights: Optional[List[float]] = None,
        dataset_target_exposures: Optional[List[int]] = None,
        data_config_path: Optional[str] = None,
    ):
        """
        Args:
            lerobot_dataset: LeRobotSingleDataset or LeRobotMixtureDataset instance.
            processor: Qwen3-VL AutoProcessor (with tokenizer + image_processor).
            data_args: DataArguments from SpaVLA training.
            action_expert: Whether to include action/state data.
            max_action_dim: Padded max action dimension.
            max_state_dim: Padded max state dimension.
            n_action_steps: Number of action prediction steps.
            conversation_template: Language prompt template. Use {lang} for task description.
            dataset_names: List of sub-dataset names for per-dataset loss logging.
            action_assistant_text: Backwards-compatible assistant context for
                non-annotated pure-action datasets. Annotation-backed datasets use
                their explicit supervision protocol instead.
            annotation_summaries: Validated source/hash/count metadata for manifests.
            dataset_summaries: Runtime I/O, statistics, and sample-index
                contracts for every underlying LeRobot dataset, including
                plain action-only datasets without annotations.
            dataset_sampling_weights: Optional dataset-level mixture weights.
                These are consumed by the distributed sampler; they do not
                change the underlying ConcatDataset or dataset_id mapping.
            dataset_target_exposures: Optional exact per-epoch exposure counts.
                Formal co-training uses this to select a deterministic subset
                from large annotation pools without rewriting those pools.
        """
        super().__init__()
        self.dataset = lerobot_dataset
        self.processor = processor
        self.data_args = data_args
        self.action_expert = action_expert
        self.max_action_dim = max_action_dim
        self.max_state_dim = max_state_dim
        self.n_action_steps = n_action_steps
        self.conversation_template = conversation_template
        self.merge_size = getattr(processor.image_processor, "merge_size", 2)
        self.dataset_names = dataset_names or []
        self._per_sample_n_cameras = per_sample_n_cameras
        self._per_sample_text_costs = per_sample_text_costs
        self._per_sample_max_grid_heights = per_sample_max_grid_heights
        self._per_sample_grid_height_sums = per_sample_grid_height_sums
        self.action_assistant_text = str(action_assistant_text)
        self.annotation_summaries = annotation_summaries or []
        self.dataset_summaries = dataset_summaries or []
        self.mixture_sampling_groups = self._build_mixture_sampling_groups(
            dataset_sampling_weights, dataset_target_exposures
        )
        self.data_config_path = data_config_path

    def _build_mixture_sampling_groups(
        self,
        dataset_sampling_weights: Optional[List[float]],
        dataset_target_exposures: Optional[List[int]],
    ) -> Optional[List[dict]]:
        if dataset_sampling_weights is None:
            return None
        sources = (self.dataset.datasets if isinstance(self.dataset, ConcatDataset)
                   else [self.dataset])
        if len(dataset_sampling_weights) != len(sources):
            raise ValueError(
                "dataset_sampling_weights has "
                f"{len(dataset_sampling_weights)} entries for "
                f"{len(sources)} datasets"
            )
        if (
            dataset_target_exposures is not None
            and len(dataset_target_exposures) != len(sources)
        ):
            raise ValueError(
                "dataset_target_exposures has "
                f"{len(dataset_target_exposures)} entries for "
                f"{len(sources)} datasets"
            )

        groups = []
        start = 0
        for dataset_id, (dataset, raw_weight) in enumerate(
            zip(sources, dataset_sampling_weights)
        ):
            weight = float(raw_weight)
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(
                    f"dataset sampling weight must be finite and positive, got "
                    f"{raw_weight!r} for dataset {dataset_id}"
                )
            stop = start + len(dataset)
            groups.append(
                {
                    "dataset_id": dataset_id,
                    "name": (
                        self.dataset_names[dataset_id]
                        if dataset_id < len(self.dataset_names)
                        else str(dataset_id)
                    ),
                    "start": start,
                    "stop": stop,
                    "weight": weight,
                    **(
                        {
                            "target_exposures": int(
                                dataset_target_exposures[dataset_id]
                            )
                        }
                        if dataset_target_exposures is not None
                        else {}
                    ),
                }
            )
            start = stop
        if start != len(self.dataset):
            raise RuntimeError(
                f"mixture groups cover {start} samples, dataset has {len(self.dataset)}"
            )
        return groups

    def __len__(self) -> int:
        return len(self.dataset)

    @property
    def image_counts(self):
        """Images per sample -- the dominant cost term for batch balancing.

        VGGT and DINO encode every frame, serially when
        ``vggt_micro_batch_size=1``, so a rank's step cost tracks how many images
        it received far more closely than how many text tokens it padded to.
        SpaVLABalancedSampler packs on this.
        """
        if self._per_sample_n_cameras is not None:
            return [int(n_img) for n_img in self._per_sample_n_cameras]
        return [1] * len(self)

    @property
    def has_exact_visual_costs(self) -> bool:
        return (
            self._per_sample_max_grid_heights is not None
            and self._per_sample_grid_height_sums is not None
        )

    @property
    def vggt_max_grid_heights(self):
        if not self.has_exact_visual_costs:
            raise AttributeError("LeRobot dataset has no exact VGGT heights")
        if len(self._per_sample_max_grid_heights) != len(self):
            raise ValueError("per-sample VGGT max-height metadata length mismatch")
        return self._per_sample_max_grid_heights

    @property
    def vggt_grid_height_sums(self):
        if not self.has_exact_visual_costs:
            raise AttributeError("LeRobot dataset has no exact VGGT height sums")
        if len(self._per_sample_grid_height_sums) != len(self):
            raise ValueError("per-sample VGGT summed-height metadata length mismatch")
        return self._per_sample_grid_height_sums

    @property
    def action_counts(self):
        """Per-row action-work flags for compact-rank packing.

        Plain robot rows carry action loss.  Annotation-backed reasoning-only
        rows do not, so derive those flags from the already-materialized route
        IDs instead of assuming every LeRobot row is active.
        """
        if not hasattr(self, "_action_counts"):
            if not self.action_expert:
                self._action_counts = np.zeros(len(self), dtype=np.uint8)
            else:
                reasoning_only_id = SUPERVISION_MODE_IDS[REASONING_ONLY]

                def flags(dataset):
                    children = list(getattr(dataset, "datasets", []) or [])
                    if children:
                        return np.concatenate([flags(child) for child in children])
                    mode_ids = getattr(dataset, "_supervision_mode_ids", None)
                    if mode_ids is None:
                        return np.ones(len(dataset), dtype=np.uint8)
                    values = np.asarray(mode_ids)
                    if len(values) != len(dataset):
                        raise ValueError(
                            f"{type(dataset).__name__} reports {len(values)} "
                            f"supervision routes for {len(dataset)} rows"
                        )
                    return (values != reasoning_only_id).astype(np.uint8)

                self._action_counts = flags(self.dataset)
                if len(self._action_counts) != len(self):
                    raise ValueError(
                        f"derived {len(self._action_counts)} action flags for "
                        f"{len(self)} robot samples"
                    )
        return self._action_counts

    @property
    def lengths(self):
        """Approximate token lengths, used as the secondary grouping term.

        Visual tokens dominate sequence length: ~256 tokens per image after
        merge.  Annotated datasets carry a per-row prompt/answer cost, avoiding
        the old constant +50 that made long reasoning rows indistinguishable
        from one-line action prompts.
        """
        TOKENS_PER_IMAGE = 256  # approximate post-merge visual tokens per image
        image_counts = self.image_counts
        if self._per_sample_text_costs is None:
            text_costs = [50] * len(self)
        else:
            if len(self._per_sample_text_costs) != len(self):
                raise ValueError(
                    f"per_sample_text_costs has {len(self._per_sample_text_costs)} "
                    f"entries for {len(self)} samples"
                )
            text_costs = self._per_sample_text_costs
        return [
            n_img * TOKENS_PER_IMAGE + int(text_cost)
            for n_img, text_cost in zip(image_counts, text_costs)
        ]

    def _describe_sample(self, index: int) -> dict:
        """Best-effort provenance for one index, for failure diagnostics only.

        This runs on the failure path, so it must never raise: an exception here
        would replace the original cause with a less informative one.
        """
        info: dict = {"index": index}
        try:
            if self._per_sample_n_cameras is not None:
                info["n_images"] = int(self._per_sample_n_cameras[index])
            inner = self.dataset
            local = index
            if isinstance(inner, ConcatDataset):
                ds_idx = bisect.bisect_right(inner.cumulative_sizes, index)
                offset = inner.cumulative_sizes[ds_idx - 1] if ds_idx else 0
                local = index - offset
                sub = inner.datasets[ds_idx]
                info["dataset"] = (
                    self.dataset_names[ds_idx]
                    if ds_idx < len(self.dataset_names)
                    else ds_idx
                )
            else:
                sub = inner
                if self.dataset_names:
                    info["dataset"] = self.dataset_names[0]
            info["local_index"] = local
            task_types = getattr(sub, "_task_types", None)
            if task_types is not None:
                task_type = int(task_types[local])
                info["task_type"] = task_type
                supervision = getattr(sub, "supervision", None)
                if supervision is not None:
                    mode_ids = getattr(sub, "_supervision_mode_ids", None)
                    if mode_ids is not None:
                        info["route"] = SUPERVISION_MODES_BY_ID[
                            int(mode_ids[local])
                        ]
                    else:
                        info["route"] = supervision.mode_for_task_type(task_type)
            for attribute, key in (
                ("_episode_ids", "episode"),
                ("_frame_starts", "frame_start"),
                ("_goal_frame_indices", "goal_frame"),
            ):
                values = getattr(sub, attribute, None)
                if values is not None:
                    info[key] = int(values[local])
        except Exception as describe_error:  # diagnostics must not mask the cause
            info["describe_failed"] = (
                f"{type(describe_error).__name__}: {describe_error}"
            )
        return info

    _SAMPLE_RETRIES = 3

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        # An out-of-range index is not a read fault, and it must stay an
        # IndexError: Python's legacy iteration protocol walks __getitem__ until
        # one is raised, so converting it into anything else makes `for row in
        # dataset` never terminate.
        if index >= len(self) or index < -len(self):
            raise IndexError(
                f"index {index} is out of range for a dataset of {len(self)} samples"
            )
        for attempt in range(self._SAMPLE_RETRIES):
            try:
                return self._get_item(index)
            except SupervisionContractError:
                raise
            except ActionDimensionError:
                raise
            except Exception as exc:
                if attempt + 1 < self._SAMPLE_RETRIES:
                    logger.warning(
                        "[LeRobotAdapter] sample %s failed attempt %d/%d: %s",
                        self._describe_sample(index),
                        attempt + 1,
                        self._SAMPLE_RETRIES,
                        exc,
                    )
                    time.sleep(0.1)
                    continue
                context = self._describe_sample(index)
                detail = "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                )
                raise RuntimeError(
                    f"[LeRobotAdapter] sample {context} failed "
                    f"{self._SAMPLE_RETRIES} times; refusing to substitute a "
                    f"different row because that would change the manifested "
                    f"dataset.\n{detail}"
                ) from exc

    def _get_dataset_id(self, index: int) -> int:
        """Determine which sub-dataset an index belongs to (for ConcatDataset)."""
        if isinstance(self.dataset, ConcatDataset) and len(self.dataset_names) > 1:
            import bisect
            ds_idx = bisect.bisect_right(self.dataset.cumulative_sizes, index)
            return ds_idx
        return 0

    def _get_item(self, index: int) -> Dict[str, torch.Tensor]:
        # 1. Get raw sample from gr00t_lerobot
        sample = self.dataset[index]
        # sample keys: "action" (T, D), "image" [PIL], "lang" str, "state" (T, D) optional

        # Dataset ID for per-dataset loss logging
        dataset_id = self._get_dataset_id(index)

        images: List[Image.Image] = sample["image"]
        lang: str = sample.get("lang", "") or sample.get("language", "")
        action = sample.get("action")  # np.ndarray (T, D) or torch.Tensor
        state = sample.get("state")    # np.ndarray (T, D) or None
        supervision_mode = sample.get("annotation_supervision_mode")
        answer = sample.get("answer")

        if bool(getattr(self.data_args, "strict_sample_contract", False)):
            max_images = int(getattr(self.data_args, "max_images", 0) or 0)
            if max_images > 0 and len(images) > max_images:
                raise SupervisionContractError(
                    f"sample {self._describe_sample(index)} has {len(images)} "
                    f"images, above max_images={max_images}"
                )

        if supervision_mode == ACTION_ONLY:
            if answer is not None:
                raise SupervisionContractError(
                    "action_only sample unexpectedly contains an annotation answer"
                )
            assistant_text = ""
            supervise_assistant = False
        elif supervision_mode in {
            LEGACY_JOINT,
            REASONING_ONLY,
            REASONING_ACTION,
            INVERSE_DYNAMICS_JOINT,
            QA_THEN_ACTION,
        }:
            if not isinstance(answer, str) or not answer:
                raise SupervisionContractError(
                    f"{supervision_mode} sample is missing its annotation answer"
                )
            assistant_text = answer
            supervise_assistant = True
        elif supervision_mode is None:
            # Preserve existing behavior for non-annotation action datasets.
            assistant_text = (
                answer if isinstance(answer, str) else self.action_assistant_text
            )
            supervise_assistant = isinstance(answer, str)
        else:
            raise SupervisionContractError(
                f"Unknown annotation supervision mode {supervision_mode!r}"
            )

        prompt = (
            self.conversation_template.replace("{lang}", lang)
            if "{lang}" in self.conversation_template
            else lang
        )
        data_dict = build_action_model_inputs(
            images=images,
            prompt=prompt,
            processor=self.processor,
            assistant_text=assistant_text,
            supervise_assistant=supervise_assistant,
            exclude_assistant_from_action=(
                supervision_mode == INVERSE_DYNAMICS_JOINT
            ),
            conversation_turns=sample.get("conversation_turns"),
        )
        if bool(getattr(self.data_args, "strict_sample_contract", False)):
            seq_len = int(data_dict["input_ids"].shape[-1])
            max_length = int(self.processor.tokenizer.model_max_length)
            if seq_len > max_length:
                raise SupervisionContractError(
                    f"sample {self._describe_sample(index)} tokenizes to "
                    f"{seq_len} tokens, above model_max_length={max_length}; "
                    "refusing silent truncation"
                )
            frame_counts = data_dict.get("vggt_n_image_frames")
            vggt_images = data_dict.get("vggt_images")
            image_grids = data_dict.get("image_grid_thw")
            if frame_counts is None or vggt_images is None or image_grids is None:
                raise SupervisionContractError(
                    f"sample {self._describe_sample(index)} is missing visual "
                    "scene-boundary tensors"
                )
            if int(frame_counts.sum()) != int(vggt_images.shape[0]):
                raise SupervisionContractError(
                    f"sample {self._describe_sample(index)} declares "
                    f"{int(frame_counts.sum())} frames but materialized "
                    f"{int(vggt_images.shape[0])}"
                )
            if int(frame_counts.sum()) != len(images):
                raise SupervisionContractError(
                    f"sample {self._describe_sample(index)} supplied "
                    f"{len(images)} images but declares "
                    f"{int(frame_counts.sum())} VGGT frames"
                )
            if int(image_grids.shape[0]) != len(images):
                raise SupervisionContractError(
                    f"sample {self._describe_sample(index)} supplied "
                    f"{len(images)} images but produced "
                    f"{int(image_grids.shape[0])} Qwen image grids"
                )
        has_lm_labels = bool((data_dict["labels"] != IGNORE_INDEX).any())
        if supervise_assistant and not has_lm_labels:
            raise SupervisionContractError(
                f"{supervision_mode or 'plain'} sample requested assistant "
                "supervision but tokenization produced no LM labels"
            )
        if not supervise_assistant and has_lm_labels:
            raise SupervisionContractError(
                f"{supervision_mode or 'plain'} sample unexpectedly produced "
                "LM labels"
            )

        # 7. Action / state padding
        if self.action_expert:
            data_dict = self._add_action_data(data_dict, action, state)
            action_loss_enabled = supervision_mode != REASONING_ONLY
            data_dict["action_loss_mask"] = torch.tensor(
                float(action_loss_enabled), dtype=torch.float32
            )
            if not action_loss_enabled:
                # Type-2/3 reasoning rows contain a future observation.  Keep
                # the full distributed action graph, but make privileged
                # numeric action/state values unable to affect any activation
                # or loss on this route.
                data_dict["actions"].zero_()
                data_dict["robot_state"].zero_()
                data_dict["dof_mask"].zero_()
            data_dict["dataset_id"] = torch.tensor(dataset_id, dtype=torch.long)
            expected_mode_id = (
                SUPERVISION_MODE_IDS[supervision_mode]
                if supervision_mode is not None
                else PLAIN_ACTION_MODE_ID
            )
            sample_mode_id = int(
                sample.get("supervision_mode_id", expected_mode_id)
            )
            if sample_mode_id != expected_mode_id:
                raise SupervisionContractError(
                    "Sample supervision mode/id mismatch: "
                    f"{supervision_mode!r} -> {sample_mode_id}, expected "
                    f"{expected_mode_id}"
                )
            data_dict["supervision_mode_id"] = torch.tensor(
                sample_mode_id, dtype=torch.long
            )

        return data_dict

    def _build_messages(self, lang: str, n_images: int, answer: Optional[str] = None) -> list:
        """Compatibility wrapper around the canonical shared message builder."""
        prompt = (
            self.conversation_template.replace("{lang}", lang)
            if "{lang}" in self.conversation_template
            else lang
        )
        assistant_text = answer if answer is not None else self.action_assistant_text
        return build_action_messages(
            prompt,
            n_images,
            assistant_text=assistant_text,
        )

    def _add_action_data(self, data_dict: dict, action, state) -> dict:
        """Pad action/state to fixed dims and add to data_dict."""
        if action is not None:
            if isinstance(action, np.ndarray):
                action = torch.tensor(action, dtype=torch.float32)
            elif isinstance(action, torch.Tensor):
                action = action.float()
            T, D_act = action.shape
            if D_act > self.max_action_dim:
                raise ActionDimensionError(
                    f"Action width {D_act} exceeds configured model width "
                    f"{self.max_action_dim}"
                )

            # Truncate or pad time steps
            if T > self.n_action_steps:
                action = action[:self.n_action_steps]
            elif T < self.n_action_steps:
                pad = torch.zeros(self.n_action_steps - T, D_act, dtype=torch.float32)
                action = torch.cat([action, pad], dim=0)

            # Pad action dim
            if D_act < self.max_action_dim:
                action = torch.nn.functional.pad(action, (0, self.max_action_dim - D_act))

            dof_mask = torch.zeros(self.max_action_dim, dtype=torch.float32)
            dof_mask[:D_act] = 1.0
            data_dict["actions"] = action
            data_dict["dof_mask"] = dof_mask
        else:
            data_dict["actions"] = torch.zeros(self.n_action_steps, self.max_action_dim, dtype=torch.float32)
            data_dict["dof_mask"] = torch.zeros(self.max_action_dim, dtype=torch.float32)

        if state is not None:
            if isinstance(state, np.ndarray):
                state = torch.tensor(state, dtype=torch.float32)
            elif isinstance(state, torch.Tensor):
                state = state.float()
            # Take current step state (first row if multi-step)
            if state.ndim == 2:
                state = state[0]
            D_state = state.shape[0]
            if D_state > self.max_state_dim:
                raise ActionDimensionError(
                    f"State width {D_state} exceeds configured model width "
                    f"{self.max_state_dim}"
                )
            if D_state < self.max_state_dim:
                state = torch.nn.functional.pad(state, (0, self.max_state_dim - D_state))
            data_dict["robot_state"] = state
        else:
            data_dict["robot_state"] = torch.zeros(self.max_state_dim, dtype=torch.float32)

        return data_dict
