"""Annotation-driven LeRobot dataset for action pretraining with QA data.

Each training sample is defined by a QA annotation (jsonl), which specifies
the episode, frame range, task_type, and conversation (Q/A pair).
The underlying LeRobotSingleDataset is used to read video/action/state data.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from qwenvl.data.lerobot.prompts import (
    DIRECT_TYPE1_REASONING_TEXT_CONTRACT,
    validate_direct_type1_instruction,
    validate_natural_reasoning_conversation,
)
from qwenvl.data.lerobot.supervision import (
    ACTION_HORIZON_FRAME_END,
    INVERSE_DYNAMICS_JOINT,
    REASONING_ACTION,
    REASONING_ONLY,
    SUPERVISION_MODE_IDS,
    SUPERVISION_MODES_BY_ID,
    AnnotationSupervision,
)

logger = logging.getLogger(__name__)


class AnnotatedLeRobotDataset(Dataset):
    """Dataset indexed by QA annotation jsonl, backed by a LeRobotSingleDataset."""

    def __init__(
        self,
        ann_jsonl_path: str | Path,
        lerobot_dataset,  # LeRobotSingleDataset
        n_action_steps: int = 25,
        annotation_supervision: dict | AnnotationSupervision | None = None,
        dataset_name: str = "annotated_lerobot",
    ):
        super().__init__()
        self.lerobot_dataset = lerobot_dataset
        self.dataset_name = str(dataset_name)
        self.n_action_steps = int(n_action_steps)
        if self.n_action_steps <= 0:
            raise ValueError("n_action_steps must be positive")
        self.supervision = (
            annotation_supervision
            if isinstance(annotation_supervision, AnnotationSupervision)
            else AnnotationSupervision.from_config(
                annotation_supervision,
                dataset_name=dataset_name,
            )
        )

        # Build episode_id -> trajectory_index lookup
        self._episode_id_to_traj_idx = {}
        for i, tid in enumerate(lerobot_dataset.trajectory_ids):
            self._episode_id_to_traj_idx[int(tid)] = i

        self._n_samples = self._load_annotations(ann_jsonl_path)
        logger.info(
            "AnnotatedLeRobotDataset: %d valid samples from %s; mode=%s; "
            "enabled=%s; deferred=%s; sha256=%s",
            self._n_samples,
            ann_jsonl_path,
            self.supervision.mode,
            list(self.supervision.enabled_task_types),
            list(self.supervision.deferred_task_types),
            self.annotation_summary["source"]["sha256"],
        )

    def _load_annotations(self, ann_path: str | Path):
        """Load jsonl and store as compact numpy arrays + string lists."""
        ann_path = Path(ann_path).expanduser().resolve()
        if not ann_path.is_file():
            raise FileNotFoundError(f"Annotation JSONL does not exist: {ann_path}")

        episode_ids = []
        frame_starts = []
        goal_frame_indices = []
        task_types = []
        supervision_mode_ids = []
        selected_view_indices = []
        prompts = []
        answers = [] if self.supervision.exposes_annotation_answer else None
        observed_counts: Counter[int] = Counter()
        selected_counts: Counter[int] = Counter()
        kept_counts: Counter[int] = Counter()
        kept_mode_counts: Counter[str] = Counter()
        deferred_counts: Counter[int] = Counter()
        skipped_action = 0
        skipped_goal = 0
        skipped_missing = 0
        line_count = 0
        source_hash = hashlib.sha256()
        route_selection_hash = hashlib.sha256()
        configured_types = set(self.supervision.enabled_task_types).union(
            self.supervision.deferred_task_types
        )

        with ann_path.open("rb") as f:
            for line_number, raw_line in enumerate(f, start=1):
                source_hash.update(raw_line)
                if not raw_line.strip():
                    continue
                line_count += 1
                try:
                    ann = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ValueError(
                        f"Malformed annotation JSON at {ann_path}:{line_number}"
                    ) from exc
                episode_id = int(ann["episode_id"])
                frame_start = int(ann["frame_start"])
                task_type = int(ann["task_type"])
                observed_counts[task_type] += 1

                if task_type not in configured_types:
                    raise ValueError(
                        f"Annotation {ann_path}:{line_number} has task_type "
                        f"{task_type}, which is neither enabled nor deferred by "
                        "annotation_supervision"
                    )
                if task_type in self.supervision.deferred_task_types:
                    deferred_counts[task_type] += 1
                    continue
                selected_counts[task_type] += 1
                annotation_dataset = str(
                    ann.get("dataset", self.dataset_name)
                )
                supervision_mode = self.supervision.mode_for_record(
                    task_type,
                    dataset=annotation_dataset,
                    episode_id=episode_id,
                    frame_start=frame_start,
                )

                if frame_start < 0:
                    raise ValueError(
                        f"Annotation {ann_path}:{line_number} has negative "
                        f"frame_start={frame_start}"
                    )
                goal_frame_idx = frame_start + self.n_action_steps
                if supervision_mode in {
                    REASONING_ONLY,
                    REASONING_ACTION,
                    INVERSE_DYNAMICS_JOINT,
                }:
                    _validate_action_horizon_annotation(
                        ann,
                        ann_path=ann_path,
                        line_number=line_number,
                        frame_start=frame_start,
                        n_action_steps=self.n_action_steps,
                    )

                # Skip episodes not in this dataset
                if episode_id not in self._episode_id_to_traj_idx:
                    skipped_missing += 1
                    continue

                traj_idx = self._episode_id_to_traj_idx[episode_id]
                ep_len = int(self.lerobot_dataset.trajectory_lengths[traj_idx])

                # Every action-supervised row must contain H real targets.  The
                # underlying LeRobot reader pads out-of-range indices, which is
                # useful generally but would silently turn incomplete annotation
                # tails into repeated/zero action targets here.
                if self.supervision.supervises_action_for_mode(supervision_mode):
                    if frame_start + self.n_action_steps > ep_len:
                        skipped_action += 1
                        continue

                # Natural-language reasoning is generated from the observation
                # reached after H actions.  Type 2/3 also load that observation
                # as their second image.  It must physically exist rather than
                # being clamped to the final frame.
                if (
                    supervision_mode
                    in {
                        REASONING_ONLY,
                        REASONING_ACTION,
                        INVERSE_DYNAMICS_JOINT,
                    }
                    or task_type in (2, 3)
                ) and goal_frame_idx >= ep_len:
                    skipped_goal += 1
                    continue

                episode_ids.append(episode_id)
                frame_starts.append(frame_start)
                goal_frame_indices.append(goal_frame_idx)
                task_types.append(task_type)
                supervision_mode_ids.append(
                    SUPERVISION_MODE_IDS[supervision_mode]
                )
                selected_view_indices.append(ann.get("selected_view_idx", -1))
                convs = ann["conversations"]
                if not isinstance(convs, list) or len(convs) < 2:
                    raise ValueError(
                        f"Annotation {ann_path}:{line_number} must contain a "
                        "two-turn conversations list"
                    )
                prompt = convs[0]["value"]
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(
                        f"Annotation {ann_path}:{line_number} has an empty prompt"
                    )
                answer = None
                if answers is not None and self.supervision.exposes_answer_for_mode(
                    supervision_mode
                ):
                    answer = convs[1]["value"]
                    if not isinstance(answer, str) or not answer.strip():
                        raise ValueError(
                            f"Annotation {ann_path}:{line_number} has an "
                            "empty reasoning answer"
                        )
                if (
                    task_type == 1
                    and self.supervision.reasoning_text_contract
                    == DIRECT_TYPE1_REASONING_TEXT_CONTRACT
                ):
                    try:
                        validate_direct_type1_instruction(prompt)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Annotation {ann_path}:{line_number} violates "
                            f"reasoning_text_contract="
                            f"{self.supervision.reasoning_text_contract!r}: {exc}"
                        ) from exc
                elif (
                    task_type in {2, 3}
                    and self.supervision.reasoning_text_contract is not None
                ):
                    try:
                        validate_natural_reasoning_conversation(
                            task_type,
                            prompt,
                            convs[1]["value"],
                        )
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Annotation {ann_path}:{line_number} violates "
                            f"reasoning_text_contract="
                            f"{self.supervision.reasoning_text_contract!r}: {exc}"
                        ) from exc
                prompts.append(prompt)
                if answers is not None:
                    # Never retain a privileged answer for action-only rows,
                    # even when another route in the same source uses text.
                    answers.append(answer)
                kept_counts[task_type] += 1
                kept_mode_counts[supervision_mode] += 1
                if supervision_mode == REASONING_ACTION:
                    route_selection_hash.update(
                        (
                            f"{annotation_dataset}\0{episode_id}\0{frame_start}\0"
                            f"{task_type}\n"
                        ).encode("utf-8")
                    )

        # Store as compact numpy arrays (int32) instead of list[dict]
        self._episode_ids = np.array(episode_ids, dtype=np.int32)
        self._frame_starts = np.array(frame_starts, dtype=np.int32)
        self._goal_frame_indices = np.array(goal_frame_indices, dtype=np.int32)
        self._task_types = np.array(task_types, dtype=np.int8)
        self._supervision_mode_ids = np.array(
            supervision_mode_ids, dtype=np.int8
        )
        self._selected_view_indices = np.array(selected_view_indices, dtype=np.int8)
        self._prompts = prompts  # list[str], no dict overhead
        # Mixed routed datasets use None for action-only rows and retain strings
        # only for rows whose explicit contract supervises language.
        self._answers = answers
        n_valid = len(episode_ids)
        self.annotation_summary = {
            "source": {
                "path": str(ann_path),
                "sha256": source_hash.hexdigest(),
                "size_bytes": ann_path.stat().st_size,
                "nonempty_lines": line_count,
            },
            "supervision": self.supervision.as_dict(),
            "runtime_horizon": {
                "action_chunk_size": int(self.n_action_steps),
                "action_indices": list(range(self.n_action_steps)),
                "goal_frame_offset": int(self.n_action_steps),
                "frame_end_semantics": ACTION_HORIZON_FRAME_END,
            },
            "observed_task_type_counts": _json_counts(observed_counts),
            "selected_before_dataset_filter_counts": _json_counts(selected_counts),
            "kept_task_type_counts": _json_counts(kept_counts),
            "kept_supervision_mode_counts": {
                key: int(kept_mode_counts[key])
                for key in sorted(kept_mode_counts)
            },
            "reasoning_action_selection": {
                "algorithm": "sha256_u64_threshold_v1",
                "requested_fraction": float(
                    self.supervision.reasoning_action_fraction
                ),
                "seed": int(self.supervision.reasoning_action_seed),
                "selected_kept_rows": int(
                    kept_mode_counts.get(REASONING_ACTION, 0)
                ),
                "selected_kept_identity_sha256": (
                    route_selection_hash.hexdigest()
                ),
            },
            "deferred_task_type_counts": _json_counts(deferred_counts),
            "filtering": {
                "kept": n_valid,
                "skipped_action_target_out_of_bounds": skipped_action,
                "skipped_goal_out_of_bounds": skipped_goal,
                "skipped_episode_not_found": skipped_missing,
                "skipped_deferred": int(sum(deferred_counts.values())),
            },
        }

        logger.info(
            "Annotation filtering: %d kept, %d deferred, %d skipped "
            "(action target out of bounds), %d skipped (goal out of bounds), "
            "%d skipped (episode not found); "
            "observed task counts=%s",
            n_valid,
            sum(deferred_counts.values()),
            skipped_action,
            skipped_goal,
            skipped_missing,
            dict(sorted(observed_counts.items())),
        )
        if n_valid == 0:
            raise ValueError(
                f"No usable annotation samples remain after applying supervision "
                f"and dataset filters to {ann_path}"
            )
        return n_valid

    def __len__(self) -> int:
        return self._n_samples

    def __getitem__(self, index: int) -> dict:
        episode_id = int(self._episode_ids[index])
        frame_start = int(self._frame_starts[index])
        goal_frame_idx = int(self._goal_frame_indices[index])
        task_type = int(self._task_types[index])
        prompt = self._prompts[index]
        supervision_mode_id = int(self._supervision_mode_ids[index])
        supervision_mode = SUPERVISION_MODES_BY_ID[supervision_mode_id]

        ds = self.lerobot_dataset
        traj_idx = self._episode_id_to_traj_idx[episode_id]
        ep_len = int(ds.trajectory_lengths[traj_idx])

        # --- Read action/state via get_step_data's low-level methods ---
        ds.curr_traj_data = ds.get_trajectory_data(episode_id)

        # Action: read n_action_steps from frame_start
        action_data = []
        for action_key in ds.modality_keys["action"]:
            action_data.append(
                ds.get_state_or_action(episode_id, "action", action_key, frame_start)
            )
        action = np.concatenate(action_data, axis=1).astype(np.float16)
        if action.shape[0] != self.n_action_steps:
            raise ValueError(
                f"Annotation sample {index} loaded {action.shape[0]} action "
                f"steps, but runtime chunk_size is {self.n_action_steps}. "
                "The dataset action_indices must be exactly range(chunk_size)."
            )

        # State: read at frame_start
        state = None
        if ds.data_cfg is not None and ds.data_cfg.get("include_state", False) not in ["False", False]:
            state_data = []
            for state_key in ds.modality_keys["state"]:
                state_data.append(
                    ds.get_state_or_action(episode_id, "state", state_key, frame_start)
                )
            state = np.concatenate(state_data, axis=1).astype(np.float16)

        # --- Read video frames ---
        all_images = []
        video_keys = ds.modality_keys["video"]
        n_cameras = len(video_keys)

        # Check if annotation specifies a single view for task_type 2,3
        selected_view_idx = None
        if task_type in (2, 3) and index < len(self._selected_view_indices):
            raw_view_idx = int(self._selected_view_indices[index])
            if raw_view_idx >= 0:
                if raw_view_idx >= n_cameras:
                    raise IndexError(
                        f"selected_view_idx={raw_view_idx} exceeds {n_cameras} "
                        f"configured cameras for annotation sample {index}"
                    )
                selected_view_idx = raw_view_idx

        if selected_view_idx is not None:
            # Single view mode: only load selected camera (2 images: current + goal)
            video_key = video_keys[selected_view_idx]
            frames = self._get_video_frame(episode_id, video_key, frame_start, traj_idx)
            all_images.append(Image.fromarray(frames))
            frames = self._get_video_frame(episode_id, video_key, goal_frame_idx, traj_idx)
            all_images.append(Image.fromarray(frames))
        else:
            # Default: all cameras for current frame
            for video_key in video_keys:
                frames = self._get_video_frame(episode_id, video_key, frame_start, traj_idx)
                all_images.append(Image.fromarray(frames))

            # Goal frames for task_type 2,3 (all cameras)
            if task_type in (2, 3):
                for video_key in video_keys:
                    frames = self._get_video_frame(episode_id, video_key, goal_frame_idx, traj_idx)
                    all_images.append(Image.fromarray(frames))

        # --- Build language from conversations ---

        # Apply transforms to action/state
        raw_data = {}
        for i, action_key in enumerate(ds.modality_keys["action"]):
            raw_data[action_key] = action_data[i]
        if state is not None:
            for i, state_key in enumerate(ds.modality_keys["state"]):
                raw_data[state_key] = state_data[i]
        # Apply action mode (delta/rel) if configured
        raw_data = ds._apply_action_mode(raw_data)
        transformed = ds.transforms(raw_data)

        # Re-concatenate transformed action
        action_transformed = []
        for action_key in ds.modality_keys["action"]:
            action_transformed.append(transformed[action_key])
        action = np.concatenate(action_transformed, axis=1).astype(np.float16)

        if state is not None:
            state_transformed = []
            for state_key in ds.modality_keys["state"]:
                state_transformed.append(transformed[state_key])
            state = np.concatenate(state_transformed, axis=1).astype(np.float16)

        sample = {
            "action": action,
            "image": all_images,
            "lang": prompt,
            "language": prompt,
            "annotation_supervision_mode": supervision_mode,
            "supervision_mode_id": supervision_mode_id,
        }
        if self._answers is not None and self._answers[index] is not None:
            sample["answer"] = self._answers[index]
        if state is not None:
            sample["state"] = state

        return sample

    def _get_video_frame(
        self, episode_id: int, video_key: str, frame_idx: int, traj_idx: int
    ) -> np.ndarray:
        """Read a single video frame using the lerobot dataset's video loading."""
        ds = self.lerobot_dataset
        # Annotation-backed goal frames must never be silently clamped.  The
        # constructor filters incomplete tails, so reaching this check means
        # the dataset metadata or runtime indexing contract changed afterward.
        ep_len = int(ds.trajectory_lengths[traj_idx])
        if frame_idx < 0 or frame_idx >= ep_len:
            raise IndexError(
                f"Requested video frame {frame_idx} outside episode "
                f"{episode_id} bounds [0, {ep_len}); refusing to repeat a "
                "boundary frame"
            )

        key = video_key
        assert key.startswith("video."), f"Video key must start with 'video.', got {key}"
        sub_key = key.replace("video.", "")
        video_path = ds.get_video_path(episode_id, sub_key)

        assert ds.curr_traj_data is not None
        timestamp = ds.curr_traj_data["timestamp"].to_numpy()
        video_timestamp = np.array([timestamp[frame_idx]])

        if ds._lerobot_version == "v3.0":
            episode_meta = ds.trajectory_ids_to_metadata.get(episode_id, {})
            from_timestamps = episode_meta.get("videos/from_timestamps", {})
            original_video_key = ds.lerobot_modality_meta.video[sub_key].original_key
            if original_video_key is None:
                original_video_key = sub_key
            from_timestamp = float(from_timestamps.get(original_video_key, 0.0))
            video_timestamp = video_timestamp + from_timestamp

        from qwenvl.data.lerobot.video import get_frames_by_timestamps
        frames = get_frames_by_timestamps(
            video_path.as_posix(),
            video_timestamp,
            video_backend=ds.video_backend,
            video_backend_kwargs=ds.video_backend_kwargs,
        )
        return frames[0]  # (H, W, C)


def _validate_action_horizon_annotation(
    annotation: dict,
    *,
    ann_path: Path,
    line_number: int,
    frame_start: int,
    n_action_steps: int,
) -> None:
    """Reject reasoning text that was generated for another time horizon.

    Historical ``chunk25`` files used an inclusive 25-observation window: their
    answers describe ``state[t] -> state[t+24]`` even though ``frame_end`` is
    stored as ``t+25``.  A numeric equality check on frame_end alone therefore
    cannot prove alignment.  New reasoning sources must carry both explicit
    fields written by the action-horizon annotation generator.
    """
    raw_chunk_size = annotation.get("action_chunk_size")
    if isinstance(raw_chunk_size, bool):
        raw_chunk_size = None
    try:
        action_chunk_size = int(raw_chunk_size)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Annotation {ann_path}:{line_number} is missing a valid integer "
            "action_chunk_size; legacy frame-window annotations cannot be used "
            "for reasoning/action alignment"
        ) from exc
    if action_chunk_size != int(n_action_steps):
        raise ValueError(
            f"Annotation {ann_path}:{line_number} action_chunk_size="
            f"{action_chunk_size} does not match runtime n_action_steps="
            f"{n_action_steps}"
        )

    semantics = annotation.get("frame_end_semantics")
    if semantics != ACTION_HORIZON_FRAME_END:
        raise ValueError(
            f"Annotation {ann_path}:{line_number} frame_end_semantics="
            f"{semantics!r}; expected {ACTION_HORIZON_FRAME_END!r}"
        )
    expected_frame_end = int(frame_start) + int(n_action_steps)
    try:
        frame_end = int(annotation["frame_end"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Annotation {ann_path}:{line_number} is missing a valid frame_end"
        ) from exc
    if frame_end != expected_frame_end:
        raise ValueError(
            f"Annotation {ann_path}:{line_number} frame_end={frame_end}; "
            f"runtime chunk requires frame_start+n_action_steps="
            f"{expected_frame_end}"
        )


def _json_counts(counts: Counter[int]) -> dict[str, int]:
    """Return deterministic JSON-safe task-type counts."""
    return {str(key): int(counts[key]) for key in sorted(counts)}
