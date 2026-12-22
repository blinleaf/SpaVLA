"""Current-frame episode QA routing, separate from legacy two-frame annotations.

Sampling is stateless in (seed, epoch, episode, frame). The epoch is shared with
persistent DataLoader workers; neither rank nor worker count changes the route.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import torch
from torch.utils.data import Dataset

from qwenvl.data.lerobot.action_inputs import build_spatial_action_turns
from qwenvl.data.lerobot.supervision import (
    ACTION_ONLY, QA_THEN_ACTION, REASONING_ACTION, SupervisionContractError,
)


def spatial_routing_datasets(dataset):
    """Walk ordinary/CostAware concatenations and adapters without side effects."""
    if isinstance(dataset, SpatialInstructionDataset):
        yield dataset
    elif hasattr(dataset, "datasets"):
        for child in dataset.datasets:
            yield from spatial_routing_datasets(child)
    elif hasattr(dataset, "dataset"):
        yield from spatial_routing_datasets(dataset.dataset)


class SpatialInstructionDataset(Dataset):
    """One retained base action window, one current frame, one sampled QA route."""

    def __init__(self, *, episode_jsonl, lerobot_dataset, n_action_steps,
                 probabilities=(0.30, 0.70), seed=42,
                 episode_partition="annotated", window_repeats=1, camera_keys=None):
        self.dataset = lerobot_dataset
        # None preserves the old single-camera API. Factory supplies exact
        # reader order; optional per-episode order only permutes that sample.
        self.camera_keys = tuple(camera_keys) if camera_keys is not None else None
        self.n_images = len(self.camera_keys) if self.camera_keys is not None else 1
        if not 1 <= self.n_images <= 3 or (self.camera_keys is not None and len(set(self.camera_keys)) != self.n_images):
            raise ValueError("Spatial routing requires 1--3 distinct current-time cameras")
        self.n_action_steps = int(n_action_steps)
        self.seed = int(seed)
        if episode_partition not in {"annotated", "unannotated"}:
            raise ValueError("episode_partition must be annotated or unannotated")
        if type(window_repeats) is not int or window_repeats < 1:
            raise ValueError("window_repeats must be a positive integer")
        self.episode_partition, self.window_repeats = episode_partition, window_repeats
        self.probabilities = tuple(float(p) for p in probabilities)
        # Current contract: type1 / 2.1 only. Explicit three-way configs remain
        # readable for reproduction, but 2.2 is disabled unless opted into.
        if len(self.probabilities) == 2:
            self.probabilities += (0.0,)
        if (len(self.probabilities) != 3
                or any(not math.isfinite(p) or p < 0 for p in self.probabilities)
                or not math.isclose(sum(self.probabilities), 1.0, abs_tol=1e-9)):
            raise ValueError("spatial route probabilities must be two (or legacy three) nonnegative values summing to 1")
        if self.n_action_steps < 1:
            raise ValueError("action chunk size must be positive")
        if episode_partition == "unannotated" and self.probabilities != (1.0, 0.0, 0.0):
            raise ValueError("unannotated episodes must use type1 exclusively")
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        path = Path(episode_jsonl).expanduser().resolve()
        payload = path.read_bytes()
        self.episodes = {}
        lengths = dict(zip(map(int, lerobot_dataset.trajectory_ids),
                           map(int, lerobot_dataset.trajectory_lengths)))
        for line_number, line in enumerate(payload.splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            episode = row["episode_id"]
            if row.get("schema_version") != "robot_spatial_episode_v1":
                raise ValueError(f"Unsupported episode schema at {path}:{line_number}")
            if type(episode) is not int or episode in self.episodes:
                raise ValueError(f"Invalid/duplicate spatial episode {episode}")
            if lengths.get(episode) != row["episode_length"]:
                raise ValueError(f"Spatial episode {episode} does not match runtime dataset length")
            if row["dataset"] != lerobot_dataset.dataset_path.name:
                raise ValueError("Spatial annotations belong to a different dataset")
            order = row.get("runtime_camera_order")
            if order is not None and (self.camera_keys is None or not isinstance(order, list)
                    or len(order) != self.n_images or set(order) != set(self.camera_keys)):
                raise ValueError("Episode camera order must be a permutation of configured camera keys")
            if not isinstance(row.get("original_instruction"), str) or not row["original_instruction"].strip():
                raise ValueError(f"Spatial episode {episode} is missing its original instruction")
            for field, family in (("qa_2_1", "2.1"), ("qa_2_2", "2.2")):
                if not isinstance(row.get(field), list):
                    raise ValueError(f"Spatial episode {episode} has invalid {field}")
                for qa in row[field]:
                    if (qa.get("family") != family or qa.get("accepted") is not True
                            or not str(qa.get("id", "")).startswith(family + ".")
                            or any(not isinstance(qa.get(k), str) or not qa[k].strip()
                                   for k in ("training_question", "answer"))):
                        raise ValueError(f"Invalid {field} QA in spatial episode {episode}")
            self.episodes[episode] = row
        if not self.episodes:
            raise ValueError("Spatial instruction pool is empty")

        # Retain the base pause-filtered ordering and exact action normalization.
        # Only complete H-step windows; unlike inverse dynamics, no I_(t+H) is needed.
        self._base_indices, self._episode_ids, self._frame_starts = [], [], []
        excluded_tail = 0
        for index, (episode, frame) in enumerate(lerobot_dataset.all_steps):
            episode, frame = int(episode), int(frame)
            if (episode in self.episodes) != (episode_partition == "annotated"):
                continue
            if frame + self.n_action_steps > lengths[episode]:
                excluded_tail += 1
                continue
            self._base_indices.append(index)
            self._episode_ids.append(episode)
            self._frame_starts.append(frame)
        if not self._base_indices:
            raise ValueError("No complete action windows in the requested episode subset")
        unique_windows = len(self._base_indices)
        # Distinct logical repetitions permit a fresh QA draw for each pass.
        # Repeat zero preserves the legacy seed key exactly.
        self._repeat_ids = [r for r in range(window_repeats) for _ in range(unique_windows)] if window_repeats > 1 else None
        self._base_indices *= window_repeats
        self._episode_ids *= window_repeats
        self._frame_starts *= window_repeats

        # A fixed upper estimate per episode avoids stale balancing costs when
        # routes change each epoch. All routes have the same current-time views.
        episode_costs = {}
        for episode, row in self.episodes.items():
            texts = [row["original_instruction"]]
            for field, probability in zip(("qa_2_1", "qa_2_2"), self.probabilities[1:]):
                if probability == 0:
                    continue
                texts.extend(q["training_question"] + "\n" + q["answer"] + "\n"
                             + (row["original_instruction"] if field == "qa_2_2" else "")
                             for q in row[field])
            episode_costs[episode] = max(len(re.findall(r"\w+|[^\w\s]", t)) + 24 for t in texts)
        self.text_costs = [episode_costs.get(e, 50) for e in self._episode_ids]
        self.annotation_summary = {
            "source": {"path": str(path), "sha256": hashlib.sha256(payload).hexdigest(),
                       "size_bytes": len(payload), "nonempty_lines": len(self.episodes)},
            "schema": "robot_spatial_episode_v1",
            "scope": ("delivered_episodes_only_complete_action_windows" if episode_partition == "annotated"
                      else "unannotated_episode_complement_complete_action_windows"),
            "episode_partition": episode_partition, "window_repeats": window_repeats,
            "unique_complete_windows": unique_windows,
            "kept_samples": len(self), "excluded_incomplete_windows": excluded_tail,
            "kept_episodes": len(set(self._episode_ids)),
            "action_chunk_size": self.n_action_steps,
            "runtime_images": "one_current_frame_I_t; one_scene_per_sample",
            "runtime_n_cameras": self.n_images,
            "runtime_camera_order": "per_episode_runtime_camera_order_or_configured_order",
            "answer_action_context": "all_nonpadding_tokens",
            "supervision": {"mode": "spatial_episode_routed",
                            "reasoning_action_inference": "generate_then_action",
                            "probabilities": dict(zip(("type1", "2.1", "2.2"), self.probabilities)),
                            "missing_family": "fallback_to_original_instruction",
                            "sampling_seed": self.seed,
                            "sampling_key": "seed,epoch,episode_id,frame_start" + (",repeat_id" if window_repeats > 1 else "")},
            "kept_supervision_mode_counts": self.route_counts(epoch=0),
            "mode_counts_epoch": 0,
            "possible_supervision_modes": [mode for mode, field, probability in (
                (ACTION_ONLY, None, 1.0),
                (REASONING_ACTION, "qa_2_1", self.probabilities[1]),
                (QA_THEN_ACTION, "qa_2_2", self.probabilities[2]),
            ) if probability > 0 and (field is None or any(self.episodes.get(e, {}).get(field, [])
                                                          for e in set(self._episode_ids)))],
            "qa22_policy": ("legacy_current_frame_action_context" if self.probabilities[2] > 0
                            else "excluded_from_robot_routes; separate_evidence_time_vqa_only"),
            "label_warning": ("2.2 labels describe frame 0; temporal validity at I_t is not verified"
                              if self.probabilities[2] > 0 else None),
        }

    def __len__(self):
        return len(self._base_indices)

    def set_epoch(self, epoch):
        if int(epoch) < 0:
            raise ValueError("epoch must be nonnegative")
        self._epoch.fill_(int(epoch))

    def select(self, index, *, epoch=None):
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        episode, frame = self._episode_ids[index], self._frame_starts[index]
        if episode not in self.episodes:
            return "type1", None
        epoch = int(self._epoch.item()) if epoch is None else int(epoch)
        seed_key = f"{self.seed}:{epoch}:{episode}:{frame}"
        if self._repeat_ids is not None and self._repeat_ids[index]:
            seed_key += f":repeat:{self._repeat_ids[index]}"
        digest = hashlib.blake2b(seed_key.encode(), digest_size=16).digest()
        draw = int.from_bytes(digest[:8], "little") / 2**64
        p1, p21, p22 = self.probabilities
        if p22 == 0:
            # Do not let floating-point boundary rounding resurrect a disabled route.
            family = "type1" if p21 == 0 or draw < p1 else "2.1"
        else:
            family = "type1" if draw < p1 else ("2.1" if draw < p1 + p21 else "2.2")
        row = self.episodes[episode]
        choices = row.get("qa_" + family.replace(".", "_"), [])
        if family == "type1" or not choices:
            return "type1", None
        qa = choices[int.from_bytes(digest[8:], "little") % len(choices)]
        return family, qa

    def route_counts(self, *, epoch=None):
        modes = {"type1": ACTION_ONLY, "2.1": REASONING_ACTION, "2.2": QA_THEN_ACTION}
        return dict(Counter(modes[self.select(i, epoch=epoch)[0]] for i in range(len(self))))

    def __getitem__(self, index):
        family, qa = self.select(index)
        row = self.episodes.get(self._episode_ids[index])
        sample = dict(self.dataset[self._base_indices[index]])
        if len(sample["image"]) != self.n_images or sample["action"].shape[0] != self.n_action_steps:
            raise SupervisionContractError("Spatial routing requires one current time per camera and an exact H-step action")
        if row is not None and row.get("runtime_camera_order") is not None:
            order = row["runtime_camera_order"]
            sample["image"] = [sample["image"][self.camera_keys.index(key)] for key in order]
        original = sample["lang"]
        if row is not None and " ".join(original.lower().split()) != " ".join(row["original_instruction"].lower().split()):
            raise SupervisionContractError("Runtime instruction differs from annotated episode")
        # Type1 preserves the runtime instruction exactly (including case).
        answer = None if qa is None else qa["answer"]
        question = None if qa is None else qa["training_question"]
        instruction = None if family == "2.1" else original
        sample.update({
            "annotation_supervision_mode": {"type1": ACTION_ONLY, "2.1": REASONING_ACTION,
                                             "2.2": QA_THEN_ACTION}[family],
            "answer": answer,
            "conversation_turns": build_spatial_action_turns(
                instruction=instruction, question=question, answer=answer, n_images=self.n_images),
            "spatial_route": family, "spatial_qa_id": None if qa is None else qa["id"],
            "spatial_evidence_frames": [] if qa is None else qa["frame_indices"],
            "episode_id": self._episode_ids[index], "frame_start": self._frame_starts[index],
        })
        return sample
