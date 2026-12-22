"""Length-grouped sampling that also equalizes per-rank cost.

``DistributedLengthGroupedSampler`` sorts within megabatches and then hands each
rank ``indices[rank::world_size]``.  Two things go wrong for mixed-image
co-training:

1. The megabatch is sized by the *per-device* batch, so it is smaller than one
   global step.  A rank's rows are drawn across several independently-sorted
   blocks, which destroys the grouping -- measured on the Bridge H4 mix, 100% of
   per-device batches contained both the shortest and longest rows.
2. Even with a correctly-sized megabatch, giving each rank a contiguous slice of
   globally-sorted indices concentrates every long row on one rank.  Grouping
   works, but the step waits on that rank, and peak memory must be budgeted for
   it while the other ranks idle.

This sampler instead follows the shape used by LLaVA/prismatic's
``SplitModalitySampler``: shuffle, cut into global batches, sort each global
batch by cost, then greedily assign rows to whichever rank currently has the
least accumulated cost (longest-processing-time-first).  Each rank ends up with
the same number of rows and near-identical total cost, so grouping and balance
hold at the same time.

Cost is dominated by visual work, not text length.  When exact image metadata
is available, the sampler models the legacy VGGT rectangle as
``frames * tallest_aligned_height`` and QwenViT as additive aligned grid rows;
text length remains a secondary tie breaker.  Without that sidecar it retains
the legacy image-count estimate.
"""

from __future__ import annotations

import math
from typing import Any, Iterator, List, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler


def _allocate_weighted_counts(
    total_size: int, probabilities: Sequence[float]
) -> List[int]:
    """Allocate an integer total with deterministic largest remainders."""

    raw = [float(probability) * int(total_size) for probability in probabilities]
    counts = [math.floor(value) for value in raw]
    remaining = int(total_size) - sum(counts)
    order = sorted(
        range(len(raw)),
        key=lambda index: (-(raw[index] - counts[index]), index),
    )
    for index in order[:remaining]:
        counts[index] += 1
    return counts


def build_mixture_epoch_plan(
    mixture_groups: Sequence[dict[str, Any]],
    *,
    dataset_size: int,
    global_batch_size: int,
    align_declared_exposures: bool = False,
) -> dict[str, Any]:
    """Validate a dataset mixture and produce its exact global epoch counts.

    ``weight`` is a dataset-level sampling weight, not a per-row weight. When
    every group declares ``target_exposures``, those counts define one exact
    epoch and may intentionally select only part of a large source. Otherwise
    the legacy behavior makes the epoch long enough to visit every row once.
    """

    if not mixture_groups:
        raise ValueError("mixture_groups must not be empty")
    if dataset_size <= 0:
        raise ValueError(f"dataset_size must be positive, got {dataset_size}")
    if global_batch_size <= 0:
        raise ValueError(
            f"global_batch_size must be positive, got {global_batch_size}"
        )

    normalized_groups: List[dict[str, Any]] = []
    expected_start = 0
    total_weight = 0.0
    for group_index, raw_group in enumerate(mixture_groups):
        start = int(raw_group["start"])
        stop = int(raw_group["stop"])
        weight = float(raw_group["weight"])
        if start != expected_start or stop <= start:
            raise ValueError(
                "mixture groups must be positive, contiguous ranges: "
                f"group {group_index} has [{start}, {stop}), expected start "
                f"{expected_start}"
            )
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(
                f"mixture group {group_index} has invalid weight {weight}"
            )
        normalized_groups.append(
            {
                "dataset_id": int(raw_group.get("dataset_id", group_index)),
                "name": str(raw_group.get("name", group_index)),
                "start": start,
                "stop": stop,
                "length": stop - start,
                "weight": weight,
                **(
                    {"target_exposures": int(raw_group["target_exposures"])}
                    if raw_group.get("target_exposures") is not None
                    else {}
                ),
            }
        )
        expected_start = stop
        total_weight += weight

    if expected_start != int(dataset_size):
        raise ValueError(
            f"mixture groups cover {expected_start} rows, dataset has "
            f"{dataset_size}"
        )

    explicit = ["target_exposures" in group for group in normalized_groups]
    if any(explicit) and not all(explicit):
        raise ValueError(
            "target_exposures must be declared for every mixture group or none"
        )
    if all(explicit):
        counts = [int(group["target_exposures"]) for group in normalized_groups]
        if any(count <= 0 for count in counts):
            raise ValueError("every target_exposures value must be positive")
        total_size = sum(counts)
        probabilities = [count / total_size for count in counts]
        configured_probabilities = [
            group["weight"] / total_weight for group in normalized_groups
        ]
        if any(
            not math.isclose(actual, configured, rel_tol=0.0, abs_tol=1e-12)
            for actual, configured in zip(probabilities, configured_probabilities)
        ):
            raise ValueError(
                "target_exposures ratios disagree with sampling_weight ratios"
            )
        declared_total_size = total_size
        alignment_samples = (-total_size) % global_batch_size
        if alignment_samples:
            if not align_declared_exposures:
                raise ValueError(
                    f"exact mixture epoch size {total_size} is not divisible by "
                    f"global batch size {global_batch_size}; adjust exposure "
                    "counts or explicitly enable declared-exposure alignment"
                )
            total_size += alignment_samples
            counts = _allocate_weighted_counts(total_size, probabilities)
            strategy = "batch_aligned_declared_exposure_ratios"
        else:
            strategy = "exact_declared_exposures"
    else:
        probabilities = [
            group["weight"] / total_weight for group in normalized_groups
        ]
        minimum_total = max(
            math.ceil(group["length"] / probability)
            for group, probability in zip(normalized_groups, probabilities)
        )
        total_size = math.ceil(minimum_total / global_batch_size) * global_batch_size
        while True:
            counts = _allocate_weighted_counts(total_size, probabilities)
            if all(
                count >= group["length"]
                for count, group in zip(counts, normalized_groups)
            ):
                break
            total_size += global_batch_size
        strategy = "exact_dataset_weighted_oversample"

    for group, probability, count in zip(
        normalized_groups, probabilities, counts
    ):
        group["probability"] = probability
        group["epoch_samples"] = count
        group["oversample_factor"] = count / group["length"]

    result = {
        "strategy": strategy,
        "dataset_size": int(dataset_size),
        "global_batch_size": int(global_batch_size),
        "epoch_size": int(total_size),
        "groups": normalized_groups,
    }
    if all(explicit):
        result["declared_epoch_size"] = int(declared_total_size)
        result["batch_alignment_samples"] = int(total_size - declared_total_size)
    return result


def greedy_balance(
    sorted_indices: Sequence[int],
    costs: Sequence[float],
    num_buckets: int,
) -> List[List[int]]:
    """Assign cost-sorted indices to equal-size buckets, levelling total cost.

    ``sorted_indices`` must already be ordered by descending cost: placing the
    most expensive rows first is what makes the greedy choice near-optimal.
    Every bucket receives exactly ``len(sorted_indices) // num_buckets`` rows,
    because each rank must run the same number of forward passes to keep the
    distributed graph and the optimizer step in lockstep.
    """
    if len(sorted_indices) % num_buckets != 0:
        raise ValueError(
            f"{len(sorted_indices)} indices do not divide evenly into "
            f"{num_buckets} buckets"
        )
    per_bucket = len(sorted_indices) // num_buckets
    buckets: List[List[int]] = [[] for _ in range(num_buckets)]
    totals = [0.0] * num_buckets

    for index in sorted_indices:
        target = min(range(num_buckets), key=totals.__getitem__)
        buckets[target].append(index)
        totals[target] += costs[index]
        if len(buckets[target]) == per_bucket:
            # Full: exclude from further consideration without reordering.
            totals[target] = math.inf
    return buckets


def greedy_balance_modalities(
    sorted_indices: Sequence[int],
    costs: Sequence[float],
    action_counts: Sequence[int],
    num_buckets: int,
) -> List[List[int]]:
    """Balance active action rows first, then level visual/token cost.

    Compact action execution makes one robot row materially more expensive than
    one VQA-only row, but that ratio depends on sequence length, horizon, and
    hardware.  A scalar guessed weight is therefore brittle.  Instead, assign
    active rows to the least-action-loaded rank (cost breaks ties), which keeps
    action counts within one whenever the equal bucket capacities permit it.
    Fill the remaining slots by the ordinary visual/token cost afterwards.
    """

    if len(sorted_indices) % num_buckets != 0:
        raise ValueError(
            f"{len(sorted_indices)} indices do not divide evenly into "
            f"{num_buckets} buckets"
        )
    per_bucket = len(sorted_indices) // num_buckets
    buckets: List[List[int]] = [[] for _ in range(num_buckets)]
    cost_totals = [0.0] * num_buckets
    action_totals = [0] * num_buckets

    active = [index for index in sorted_indices if int(action_counts[index]) > 0]
    inactive = [index for index in sorted_indices if int(action_counts[index]) == 0]

    for index in active:
        eligible = [
            bucket
            for bucket in range(num_buckets)
            if len(buckets[bucket]) < per_bucket
        ]
        target = min(
            eligible,
            key=lambda bucket: (
                action_totals[bucket],
                cost_totals[bucket],
                len(buckets[bucket]),
                bucket,
            ),
        )
        buckets[target].append(index)
        action_totals[target] += int(action_counts[index])
        cost_totals[target] += costs[index]

    for index in inactive:
        eligible = [
            bucket
            for bucket in range(num_buckets)
            if len(buckets[bucket]) < per_bucket
        ]
        target = min(
            eligible,
            key=lambda bucket: (
                cost_totals[bucket],
                len(buckets[bucket]),
                bucket,
            ),
        )
        buckets[target].append(index)
        cost_totals[target] += costs[index]

    return buckets


def _padding_aware_bucket_load(
    bucket: Sequence[int],
    *,
    frame_counts: Sequence[int],
    max_grid_heights: Sequence[int],
    grid_height_sums: Sequence[int],
    secondary_costs: Sequence[float],
) -> float:
    """Estimate the work of one rank after legacy batch-wide VGGT padding.

    The collator pads every frame on a rank to that rank's tallest aligned
    image.  VGGT/DINO therefore see ``sum(frames) * max(grid_height)`` rows,
    while QwenViT sees the unpadded, additive ``sum(grid_height)`` rows.  Text
    is retained only as a small secondary term.
    """

    if not bucket:
        return 0.0
    frames = sum(int(frame_counts[index]) for index in bucket)
    max_height = max(int(max_grid_heights[index]) for index in bucket)
    additive_height = sum(int(grid_height_sums[index]) for index in bucket)
    secondary = sum(float(secondary_costs[index]) for index in bucket)
    return float(frames * max_height + additive_height) + secondary


def greedy_balance_padding_aware(
    sorted_indices: Sequence[int],
    *,
    frame_counts: Sequence[int],
    max_grid_heights: Sequence[int],
    grid_height_sums: Sequence[int],
    secondary_costs: Sequence[float],
    num_buckets: int,
    action_counts: Optional[Sequence[int]] = None,
) -> List[List[int]]:
    """Minimize the slowest rank's projected padded visual work.

    ``sorted_indices`` should put the most expensive/tallest rows first.  The
    assignment uses *marginal bucket cost*, rather than adding a scalar sample
    cost, because adding one tall frame raises the padded VGGT height of every
    frame already assigned to that rank.  Active action rows are spread first
    so compact action execution remains balanced.
    """

    if len(sorted_indices) % num_buckets != 0:
        raise ValueError(
            f"{len(sorted_indices)} indices do not divide evenly into "
            f"{num_buckets} buckets"
        )
    per_bucket = len(sorted_indices) // num_buckets
    buckets: List[List[int]] = [[] for _ in range(num_buckets)]
    action_totals = [0] * num_buckets
    frame_totals = [0] * num_buckets
    max_heights = [0] * num_buckets
    summed_heights = [0] * num_buckets
    summed_secondary = [0.0] * num_buckets

    if action_counts is None:
        active: List[int] = []
        inactive = list(sorted_indices)
    else:
        active = [
            index for index in sorted_indices if int(action_counts[index]) > 0
        ]
        inactive = [
            index for index in sorted_indices if int(action_counts[index]) == 0
        ]

    def projected(bucket_index: int, sample_index: int) -> float:
        frames = frame_totals[bucket_index] + int(frame_counts[sample_index])
        max_height = max(
            max_heights[bucket_index], int(max_grid_heights[sample_index])
        )
        additive = summed_heights[bucket_index] + int(
            grid_height_sums[sample_index]
        )
        secondary = summed_secondary[bucket_index] + float(
            secondary_costs[sample_index]
        )
        return float(frames * max_height + additive) + secondary

    def assign(bucket_index: int, sample_index: int) -> None:
        buckets[bucket_index].append(sample_index)
        frame_totals[bucket_index] += int(frame_counts[sample_index])
        max_heights[bucket_index] = max(
            max_heights[bucket_index], int(max_grid_heights[sample_index])
        )
        summed_heights[bucket_index] += int(grid_height_sums[sample_index])
        summed_secondary[bucket_index] += float(secondary_costs[sample_index])

    for index in active:
        eligible = [
            bucket
            for bucket in range(num_buckets)
            if len(buckets[bucket]) < per_bucket
        ]
        target = min(
            eligible,
            key=lambda bucket: (
                action_totals[bucket],
                projected(bucket, index),
                len(buckets[bucket]),
                bucket,
            ),
        )
        assign(target, index)
        action_totals[target] += int(action_counts[index])

    for index in inactive:
        eligible = [
            bucket
            for bucket in range(num_buckets)
            if len(buckets[bucket]) < per_bucket
        ]
        target = min(
            eligible,
            key=lambda bucket: (
                projected(bucket, index),
                len(buckets[bucket]),
                bucket,
            ),
        )
        assign(target, index)

    return buckets


def group_padding_similar_batches(
    indices: Sequence[int],
    *,
    global_batch_size: int,
    window_steps: int,
    max_grid_heights: Sequence[int],
    standalone_costs: Sequence[float],
    action_counts: Optional[Sequence[int]] = None,
) -> List[List[int]]:
    """Concentrate tall rows into fewer nearby global steps.

    If one tall row appears in each of eight random steps, all eight steps pay
    the rank-wide padding penalty.  Sorting within a bounded shuffle window
    instead makes one/few intentionally tall steps and leaves the remaining
    steps short.  Active action rows are kept evenly distributed across those
    steps, so height bucketing does not turn joint training into alternating
    action-only and VQA-only phases.
    """

    if global_batch_size <= 0 or window_steps <= 0:
        raise ValueError("global_batch_size and window_steps must be positive")
    if len(indices) % global_batch_size:
        raise ValueError(
            f"{len(indices)} indices do not form complete global batches of "
            f"{global_batch_size}"
        )

    result: List[List[int]] = []
    window_size = int(global_batch_size) * int(window_steps)
    for start in range(0, len(indices), window_size):
        window = list(indices[start : start + window_size])
        steps = len(window) // global_batch_size
        if action_counts is None:
            ordered = sorted(
                window,
                key=lambda index: (
                    int(max_grid_heights[index]),
                    float(standalone_costs[index]),
                ),
                reverse=True,
            )
            result.extend(
                ordered[offset : offset + global_batch_size]
                for offset in range(0, len(ordered), global_batch_size)
            )
            continue

        # The original order is already seeded/shuffled.  Keep that order for
        # action rows and distribute them evenly; only VQA/inactive rows are
        # height-sorted to concentrate the padding tail.
        active = [index for index in window if int(action_counts[index]) > 0]
        inactive = [index for index in window if int(action_counts[index]) == 0]
        inactive.sort(
            key=lambda index: (
                int(max_grid_heights[index]),
                float(standalone_costs[index]),
            ),
            reverse=True,
        )
        active_per_step = _allocate_weighted_counts(
            len(active), [1.0 / steps] * steps
        )
        active_cursor = 0
        inactive_cursor = 0
        for count in active_per_step:
            inactive_count = global_batch_size - count
            batch = active[active_cursor : active_cursor + count]
            batch.extend(
                inactive[inactive_cursor : inactive_cursor + inactive_count]
            )
            if len(batch) != global_batch_size:
                raise RuntimeError("height bucketing produced a short global batch")
            result.append(batch)
            active_cursor += count
            inactive_cursor += inactive_count
        if active_cursor != len(active) or inactive_cursor != len(inactive):
            raise RuntimeError("height bucketing dropped or duplicated samples")
    return result


class SpaVLABalancedSampler(Sampler):
    """Distributed sampler with per-rank cost balancing inside each global batch.

    Args:
        dataset: dataset being sampled; only ``len`` is used.
        global_batch_size: per_device_batch * grad_accum * world_size.  Sizing
            the grouping unit by the *global* batch is what lets one sorted
            block cover a whole step.
        image_counts: images per sample.  The dominant cost term.
        token_counts: optional approximate sequence length, used as a secondary
            term so rows with equal image counts still group by length.
        action_counts: optional 0/1 action-work flags.  When present, compact
            action rows are balanced across ranks before visual cost is packed.
        images_weight / tokens_weight: relative cost of one image vs one token.
            The default reflects vision encoders dominating: one image is worth
            far more than the few hundred text tokens beside it.
    """

    def __init__(
        self,
        dataset,
        global_batch_size: int,
        image_counts: Sequence[int],
        token_counts: Optional[Sequence[int]] = None,
        action_counts: Optional[Sequence[int]] = None,
        vggt_max_grid_heights: Optional[Sequence[int]] = None,
        vggt_grid_height_sums: Optional[Sequence[int]] = None,
        mixture_groups: Optional[Sequence[dict[str, Any]]] = None,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        seed: int = 0,
        images_weight: float = 1.0,
        tokens_weight: float = 1.0 / 4096.0,
        cost_window_steps: int = 1,
        materialize_batches: Optional[int] = None,
        align_declared_exposures: bool = False,
    ) -> None:
        super().__init__(None)
        self.num_replicas = (
            num_replicas if num_replicas is not None
            else (dist.get_world_size() if dist.is_initialized() else 1)
        )
        self.rank = (
            rank if rank is not None
            else (dist.get_rank() if dist.is_initialized() else 0)
        )
        if global_batch_size % self.num_replicas != 0:
            raise ValueError(
                f"global_batch_size {global_batch_size} must be divisible by "
                f"world size {self.num_replicas}"
            )
        if len(image_counts) != len(dataset):
            raise ValueError(
                f"image_counts has {len(image_counts)} entries but the dataset "
                f"has {len(dataset)} samples"
            )

        self.dataset = dataset
        self.global_batch_size = int(global_batch_size)
        self.per_replica_batch_size = self.global_batch_size // self.num_replicas
        self.seed = seed
        self.epoch = 0
        self.cost_window_steps = int(cost_window_steps)
        if self.cost_window_steps <= 0:
            raise ValueError("cost_window_steps must be positive")
        self.materialize_batches = (
            int(materialize_batches) if materialize_batches is not None else None
        )
        if self.materialize_batches is not None and self.materialize_batches <= 0:
            raise ValueError("materialize_batches must be positive when provided")

        # Keep multi-million-row metadata compact.  Materializing these as
        # Python int/float lists costs several GiB per process on the formal
        # 10.24M-row VQA mix and repeats the same conversion on every rank.
        self.image_counts = np.asarray(image_counts, dtype=np.int32)
        if self.image_counts.ndim != 1:
            raise ValueError("image_counts must be one-dimensional")
        if token_counts is None:
            token_array = np.zeros(len(self.image_counts), dtype=np.float32)
        else:
            token_array = np.asarray(token_counts, dtype=np.float32)
            if token_array.shape != self.image_counts.shape:
                raise ValueError("token_counts length differs from dataset length")
        self.secondary_costs = token_array * np.float32(tokens_weight)
        self.costs = (
            self.image_counts.astype(np.float32) * np.float32(images_weight)
            + self.secondary_costs
        )
        visual_arrays = (
            vggt_max_grid_heights is not None,
            vggt_grid_height_sums is not None,
        )
        if any(visual_arrays) and not all(visual_arrays):
            raise ValueError(
                "vggt_max_grid_heights and vggt_grid_height_sums must be "
                "provided together"
            )
        self.vggt_max_grid_heights = None
        self.vggt_grid_height_sums = None
        if all(visual_arrays):
            if len(vggt_max_grid_heights) != len(dataset):
                raise ValueError(
                    "vggt_max_grid_heights length differs from dataset length"
                )
            if len(vggt_grid_height_sums) != len(dataset):
                raise ValueError(
                    "vggt_grid_height_sums length differs from dataset length"
                )
            self.vggt_max_grid_heights = np.asarray(
                vggt_max_grid_heights, dtype=np.int32
            )
            self.vggt_grid_height_sums = np.asarray(
                vggt_grid_height_sums, dtype=np.int32
            )
            frames = self.image_counts
            max_heights = self.vggt_max_grid_heights
            summed_heights = self.vggt_grid_height_sums
            invalid = (
                (frames <= 0)
                | (max_heights <= 0)
                | (summed_heights <= 0)
                | (summed_heights < max_heights)
                | (summed_heights > frames * max_heights)
            )
            if np.any(invalid):
                index = int(np.flatnonzero(invalid)[0])
                raise ValueError(
                    f"inconsistent visual cost at row {index}: "
                    f"frames={int(frames[index])}, "
                    f"max_height={int(max_heights[index])}, "
                    f"sum_height={int(summed_heights[index])}"
                )
            self.costs = (
                frames.astype(np.float32) * max_heights.astype(np.float32)
                + summed_heights.astype(np.float32)
                + self.secondary_costs
            )
        if action_counts is not None and len(action_counts) != len(dataset):
            raise ValueError(
                f"action_counts has {len(action_counts)} entries but the dataset "
                f"has {len(dataset)} samples"
            )
        self.action_counts = None
        if action_counts is not None:
            self.action_counts = (
                np.asarray(action_counts, dtype=np.uint8) > 0
            ).astype(np.uint8, copy=False)

        self.mixture_epoch_plan = None
        if mixture_groups:
            self.mixture_epoch_plan = build_mixture_epoch_plan(
                mixture_groups,
                dataset_size=len(dataset),
                global_batch_size=self.global_batch_size,
                align_declared_exposures=align_declared_exposures,
            )
            self.total_size = int(self.mixture_epoch_plan["epoch_size"])
        else:
            # Pad up to a whole number of global batches so every step is full
            # and all ranks agree on the step count.
            self.total_size = (
                math.ceil(len(dataset) / self.global_batch_size)
                * self.global_batch_size
            )
        self.num_samples = self.total_size // self.num_replicas

    @property
    def padding_aware(self) -> bool:
        return self.vggt_max_grid_heights is not None

    def _pack_batch(self, batch: Sequence[int]) -> List[List[int]]:
        ordered = sorted(batch, key=lambda index: self.costs[index], reverse=True)
        if self.padding_aware:
            return greedy_balance_padding_aware(
                ordered,
                frame_counts=self.image_counts,
                max_grid_heights=self.vggt_max_grid_heights,
                grid_height_sums=self.vggt_grid_height_sums,
                secondary_costs=self.secondary_costs,
                num_buckets=self.num_replicas,
                action_counts=self.action_counts,
            )
        if self.action_counts is None:
            return greedy_balance(ordered, self.costs, self.num_replicas)
        return greedy_balance_modalities(
            ordered,
            self.costs,
            self.action_counts,
            self.num_replicas,
        )

    def _bucket_load(self, bucket: Sequence[int]) -> float:
        if self.padding_aware:
            return _padding_aware_bucket_load(
                bucket,
                frame_counts=self.image_counts,
                max_grid_heights=self.vggt_max_grid_heights,
                grid_height_sums=self.vggt_grid_height_sums,
                secondary_costs=self.secondary_costs,
            )
        return sum(self.costs[index] for index in bucket)

    @staticmethod
    def _draw_range(
        *,
        start: int,
        length: int,
        count: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Draw a source without replacement until another pass is needed."""

        chunks = []
        full_passes, remainder = divmod(int(count), int(length))
        for _ in range(full_passes):
            chunks.append(torch.randperm(length, generator=generator) + start)
        if remainder:
            chunks.append(
                torch.randperm(length, generator=generator)[:remainder] + start
            )
        if not chunks:
            return torch.empty(0, dtype=torch.long)
        return torch.cat(chunks)

    def _sample_indices(
        self, generator: torch.Generator, total_size: int
    ) -> List[int]:
        if self.mixture_epoch_plan is None:
            indices = torch.randperm(len(self.dataset), generator=generator).tolist()
            if total_size > len(indices):
                base = list(indices)
                while len(indices) < total_size:
                    indices += base[: total_size - len(indices)]
            return indices[:total_size]

        groups = self.mixture_epoch_plan["groups"]
        probabilities = [float(group["probability"]) for group in groups]
        counts = _allocate_weighted_counts(total_size, probabilities)
        parts = [
            self._draw_range(
                start=int(group["start"]),
                length=int(group["length"]),
                count=count,
                generator=generator,
            )
            for group, count in zip(groups, counts)
        ]
        indices = torch.cat(parts)
        order = torch.randperm(len(indices), generator=generator)
        return indices[order].tolist()

    def _ordered_indices(
        self, generator: torch.Generator, max_batches: Optional[int] = None
    ) -> List[int]:
        limit = self.total_size
        if max_batches is not None:
            limit = min(limit, max_batches * self.global_batch_size)
        indices = self._sample_indices(generator, limit)

        if self.padding_aware and self.cost_window_steps > 1:
            grouped_batches = group_padding_similar_batches(
                indices,
                global_batch_size=self.global_batch_size,
                window_steps=self.cost_window_steps,
                max_grid_heights=self.vggt_max_grid_heights,
                standalone_costs=self.costs,
                action_counts=self.action_counts,
            )
        else:
            grouped_batches = [
                indices[start : start + self.global_batch_size]
                for start in range(0, limit, self.global_batch_size)
            ]

        flat: List[int] = []
        batch_costs: List[float] = []
        for batch in grouped_batches:
            buckets = self._pack_batch(batch)
            # Lay out rank-major so each rank reads a contiguous slice.
            for bucket in buckets:
                flat.extend(bucket)
            # DDP waits for the slowest rank, so the OOM/latency gate is the
            # largest projected rank load, not the batch-wide sum.
            batch_costs.append(max(self._bucket_load(bucket) for bucket in buckets))

        # Move the most expensive global batch first: if it will OOM, it should
        # OOM on step 1 rather than hours in.  This costs a little shuffling
        # quality at the epoch boundary and is the same trade prismatic makes.
        if batch_costs:
            worst = max(range(len(batch_costs)), key=batch_costs.__getitem__)
            if worst != 0:
                span = self.global_batch_size
                head = flat[:span]
                target = flat[worst * span : (worst + 1) * span]
                flat[:span] = target
                flat[worst * span : (worst + 1) * span] = head
        return flat

    def describe_mixture(self) -> Optional[dict[str, Any]]:
        """Return the exact, serializable per-epoch mixture contract."""

        if self.mixture_epoch_plan is None:
            return None
        return {
            "strategy": self.mixture_epoch_plan["strategy"],
            "epoch_size": self.mixture_epoch_plan["epoch_size"],
            "groups": [dict(group) for group in self.mixture_epoch_plan["groups"]],
        }

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        max_batches = self.materialize_batches

        # Every rank used to build the same multi-million-index Python plan.
        # Build it once on global rank zero and scatter only each rank's slice.
        # This changes no index or ordering; it removes redundant CPU work and
        # startup memory on the other ranks.
        distributed = (
            dist.is_initialized()
            and dist.get_world_size() == self.num_replicas
            and dist.get_rank() == self.rank
        )
        if distributed:
            planned_size = self.total_size
            if max_batches is not None:
                planned_size = min(
                    planned_size, max_batches * self.global_batch_size
                )
            per_rank_size = planned_size // self.num_replicas
            backend = str(dist.get_backend())
            if backend == "nccl":
                device = torch.device("cuda", torch.cuda.current_device())
            else:
                device = torch.device("cpu")
            receive = torch.empty(per_rank_size, dtype=torch.int32, device=device)
            scatter_list = None
            if self.rank == 0:
                flat = self._ordered_indices(generator, max_batches=max_batches)
                rank_major = (
                    torch.as_tensor(flat, dtype=torch.int32)
                    .reshape(
                        -1, self.num_replicas, self.per_replica_batch_size
                    )
                    .permute(1, 0, 2)
                    .reshape(self.num_replicas, -1)
                    .to(device)
                )
                scatter_list = list(rank_major.unbind(0))
            dist.scatter(receive, scatter_list=scatter_list, src=0)
            return iter(receive.cpu().tolist())

        flat = self._ordered_indices(generator, max_batches=max_batches)
        # flat is [step0_rank0..., step0_rank1..., ..., step1_rank0...]; take
        # this rank's contiguous slice out of each step.
        as_tensor = torch.as_tensor(flat).reshape(-1, self.per_replica_batch_size)
        mine = as_tensor[self.rank :: self.num_replicas]
        return iter(mine.flatten().tolist())

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        # Only the new episode-QA wrapper needs worker-visible route reseeding.
        # Ordinary datasets and legacy annotation modes retain their behavior.
        from qwenvl.data.lerobot.spatial_dataset import spatial_routing_datasets
        for dataset in spatial_routing_datasets(self.dataset):
            dataset.set_epoch(epoch)

    def describe_balance(self, epoch: int = 0, max_steps: int = 400) -> dict:
        """Per-step image-count spread across ranks, for startup logging.

        Ordering the whole dataset costs a full sort plus greedy packing -- about
        4 seconds on 1.4M rows -- and __iter__ is about to redo it, so cap the
        work at `max_steps` global batches.  The spread is a per-step property,
        so a few hundred steps estimate it to well within its own variation.
        """
        generator = torch.Generator()
        generator.manual_seed(self.seed + epoch)
        flat = self._ordered_indices(generator, max_batches=max_steps)
        per_step_rank = torch.as_tensor(
            [self.image_counts[i] for i in flat]
        ).reshape(-1, self.num_replicas, self.per_replica_batch_size).sum(dim=2)
        slowest = per_step_rank.max(dim=1).values.float()
        mean = per_step_rank.float().mean()
        result = {
            "mean_images_per_rank_step": float(mean),
            "mean_slowest_rank": float(slowest.mean()),
            "p99_slowest_rank": float(slowest.quantile(0.99)),
            "max_slowest_rank": float(slowest.max()),
            "straggler_ratio": float(slowest.mean() / mean),
            "cost_window_steps": self.cost_window_steps,
            "padding_aware": self.padding_aware,
        }
        if self.padding_aware:
            shaped = torch.as_tensor(flat).reshape(
                -1, self.num_replicas, self.per_replica_batch_size
            )
            projected = torch.empty(
                (shaped.shape[0], shaped.shape[1]), dtype=torch.float64
            )
            padded_rows = torch.empty_like(projected)
            for step in range(shaped.shape[0]):
                for rank in range(shaped.shape[1]):
                    bucket = shaped[step, rank].tolist()
                    frames = sum(self.image_counts[index] for index in bucket)
                    max_height = max(
                        self.vggt_max_grid_heights[index] for index in bucket
                    )
                    padded_rows[step, rank] = frames * max_height
                    projected[step, rank] = self._bucket_load(bucket)
            padded_mean = padded_rows.mean()
            padded_slowest = padded_rows.max(dim=1).values
            projected_mean = projected.mean()
            projected_slowest = projected.max(dim=1).values
            result.update(
                {
                    "mean_vggt_padded_grid_rows_per_rank_step": float(padded_mean),
                    "mean_slowest_vggt_padded_grid_rows": float(
                        padded_slowest.mean()
                    ),
                    "p99_slowest_vggt_padded_grid_rows": float(
                        padded_slowest.quantile(0.99)
                    ),
                    "vggt_padding_straggler_ratio": float(
                        padded_slowest.mean() / padded_mean
                    ),
                    "mean_projected_cost_per_rank_step": float(projected_mean),
                    "mean_slowest_projected_cost": float(
                        projected_slowest.mean()
                    ),
                    "projected_cost_straggler_ratio": float(
                        projected_slowest.mean() / projected_mean
                    ),
                }
            )
        if self.action_counts is not None:
            per_step_action = torch.as_tensor(
                [self.action_counts[i] for i in flat]
            ).reshape(
                -1, self.num_replicas, self.per_replica_batch_size
            ).sum(dim=2)
            action_mean = per_step_action.float().mean()
            action_slowest = per_step_action.max(dim=1).values.float()
            result.update(
                {
                    "mean_actions_per_rank_step": float(action_mean),
                    "mean_slowest_action_rank": float(action_slowest.mean()),
                    "p99_slowest_action_rank": float(
                        action_slowest.quantile(0.99)
                    ),
                    "max_slowest_action_rank": float(action_slowest.max()),
                    "action_straggler_ratio": float(
                        action_slowest.mean() / action_mean
                    ) if float(action_mean) > 0 else 1.0,
                }
            )
        return result
