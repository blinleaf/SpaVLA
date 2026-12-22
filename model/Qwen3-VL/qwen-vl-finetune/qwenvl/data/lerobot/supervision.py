"""Explicit supervision contracts for annotation-backed action datasets.

The annotation files contain assistant answers that may be useful for future
reasoning co-training, but a structured action answer is privileged information
when the same sample is also supervised by a continuous action target.  This
module makes that choice explicit and machine-checkable.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping

from qwenvl.data.lerobot.prompts import (
    DIRECT_TYPE1_REASONING_TEXT_CONTRACT,
    NATURAL_REASONING_TEXT_CONTRACT,
)


ACTION_ONLY = "action_only"
LEGACY_JOINT = "legacy_joint"
REASONING_ONLY = "reasoning_only"
REASONING_ACTION = "reasoning_action"
INVERSE_DYNAMICS_JOINT = "inverse_dynamics_joint"
QA_THEN_ACTION = "qa_then_action"
ROUTED = "routed"

# ``frame_end`` is the observation reached after executing exactly
# ``action_chunk_size`` actions beginning at ``frame_start``.  For a runtime
# action horizon H this means actions [t, t+H) and goal observation t+H.
ACTION_HORIZON_FRAME_END = "goal_observation_after_action_chunk"

PLAIN_ACTION_MODE_ID = 0
ACTION_ONLY_MODE_ID = 1
LEGACY_JOINT_MODE_ID = 2
REASONING_ONLY_MODE_ID = 3
REASONING_ACTION_MODE_ID = 4
INVERSE_DYNAMICS_JOINT_MODE_ID = 5
QA_THEN_ACTION_MODE_ID = 6

SUPERVISION_MODE_IDS = {
    ACTION_ONLY: ACTION_ONLY_MODE_ID,
    LEGACY_JOINT: LEGACY_JOINT_MODE_ID,
    REASONING_ONLY: REASONING_ONLY_MODE_ID,
    REASONING_ACTION: REASONING_ACTION_MODE_ID,
    INVERSE_DYNAMICS_JOINT: INVERSE_DYNAMICS_JOINT_MODE_ID,
    QA_THEN_ACTION: QA_THEN_ACTION_MODE_ID,
}
SUPERVISION_MODES_BY_ID = {
    mode_id: mode for mode, mode_id in SUPERVISION_MODE_IDS.items()
}

_ROUTABLE_MODES = {
    ACTION_ONLY,
    REASONING_ONLY,
    REASONING_ACTION,
    INVERSE_DYNAMICS_JOINT,
}
# Episode-level QA conversations use a separate config/schema, not old task_type routing.
_SUPPORTED_CONFIG_MODES = set(SUPERVISION_MODE_IDS).difference({QA_THEN_ACTION}).union({ROUTED})


class SupervisionContractError(ValueError):
    """A safety violation that dataset fallback must never hide."""


@dataclass(frozen=True)
class AnnotationSupervision:
    """Validated annotation supervision protocol."""

    mode: str
    enabled_task_types: tuple[int, ...]
    deferred_task_types: tuple[int, ...]
    acknowledge_privileged_action_conditioning: bool = False
    task_type_routes: tuple[tuple[int, str], ...] = ()
    reasoning_text_format: str | None = None
    reasoning_text_contract: str | None = None
    reasoning_action_inference: str | None = None
    frame_end_semantics: str | None = None
    reasoning_action_fraction: float = 0.0
    reasoning_action_seed: int = 0

    @classmethod
    def from_config(
        cls,
        value: Mapping[str, Any] | None,
        *,
        dataset_name: str,
    ) -> "AnnotationSupervision":
        if value is None:
            raise ValueError(
                f"Annotated dataset '{dataset_name}' must define "
                "'annotation_supervision'. Refusing to infer whether annotation "
                "answers may enter the VLM context."
            )
        if not isinstance(value, Mapping):
            raise TypeError(
                f"Dataset '{dataset_name}' annotation_supervision must be a mapping"
            )

        mode = str(value.get("mode", "")).strip()
        if mode not in _SUPPORTED_CONFIG_MODES:
            raise ValueError(
                f"Dataset '{dataset_name}' has unsupported annotation supervision "
                f"mode {mode!r}; expected one of {sorted(_SUPPORTED_CONFIG_MODES)}"
            )

        task_type_routes: tuple[tuple[int, str], ...] = ()
        if mode == ROUTED:
            if "enabled_task_types" in value:
                raise ValueError(
                    f"Dataset '{dataset_name}' routed protocol derives enabled "
                    "task types from 'routes'; remove enabled_task_types"
                )
            task_type_routes = _parse_routes(
                value.get("routes"), dataset_name=dataset_name
            )
            enabled = tuple(task_type for task_type, _ in task_type_routes)
            deferred = _task_type_tuple(
                value.get("deferred_task_types", []),
                field="deferred_task_types",
                dataset_name=dataset_name,
                allow_empty=True,
            )
        else:
            enabled = _task_type_tuple(
                value.get("enabled_task_types"),
                field="enabled_task_types",
                dataset_name=dataset_name,
            )
            deferred = _task_type_tuple(
                value.get("deferred_task_types"),
                field="deferred_task_types",
                dataset_name=dataset_name,
            )
        overlap = set(enabled).intersection(deferred)
        if overlap:
            raise ValueError(
                f"Dataset '{dataset_name}' lists task types {sorted(overlap)} as "
                "both enabled and deferred"
            )

        acknowledged = bool(
            value.get("acknowledge_privileged_action_conditioning", False)
        )
        reasoning_text_format = value.get("reasoning_text_format")
        if reasoning_text_format is not None:
            reasoning_text_format = str(reasoning_text_format).strip()
        reasoning_text_contract = value.get("reasoning_text_contract")
        if reasoning_text_contract is not None:
            reasoning_text_contract = str(reasoning_text_contract).strip()
            supported_text_contracts = {
                NATURAL_REASONING_TEXT_CONTRACT,
                DIRECT_TYPE1_REASONING_TEXT_CONTRACT,
            }
            if reasoning_text_contract not in supported_text_contracts:
                raise ValueError(
                    f"Dataset '{dataset_name}' has unsupported reasoning text "
                    f"contract {reasoning_text_contract!r}; expected one of "
                    f"{sorted(supported_text_contracts)!r}"
                )
        reasoning_action_inference = value.get("reasoning_action_inference")
        if reasoning_action_inference is not None:
            reasoning_action_inference = str(reasoning_action_inference).strip()
        frame_end_semantics = value.get("frame_end_semantics")
        if frame_end_semantics is not None:
            frame_end_semantics = str(frame_end_semantics).strip()

        raw_reasoning_action_fraction = value.get(
            "reasoning_action_fraction", 0.0
        )
        if isinstance(raw_reasoning_action_fraction, bool):
            raise ValueError(
                f"Dataset '{dataset_name}' reasoning_action_fraction must be a "
                "number in [0, 1], not a boolean"
            )
        try:
            reasoning_action_fraction = float(raw_reasoning_action_fraction)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Dataset '{dataset_name}' reasoning_action_fraction must be a "
                f"number in [0, 1], got {raw_reasoning_action_fraction!r}"
            ) from exc
        if not 0.0 <= reasoning_action_fraction <= 1.0:
            raise ValueError(
                f"Dataset '{dataset_name}' reasoning_action_fraction must be in "
                f"[0, 1], got {reasoning_action_fraction}"
            )

        raw_reasoning_action_seed = value.get("reasoning_action_seed", 0)
        if isinstance(raw_reasoning_action_seed, bool):
            raise ValueError(
                f"Dataset '{dataset_name}' reasoning_action_seed must be an integer"
            )
        try:
            reasoning_action_seed = int(raw_reasoning_action_seed)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Dataset '{dataset_name}' reasoning_action_seed must be an "
                f"integer, got {raw_reasoning_action_seed!r}"
            ) from exc
        if reasoning_action_fraction > 0:
            if mode != ROUTED:
                raise ValueError(
                    f"Dataset '{dataset_name}' reasoning_action_fraction is only "
                    "supported by routed supervision"
                )
            if dict(task_type_routes).get(1) != ACTION_ONLY:
                raise ValueError(
                    f"Dataset '{dataset_name}' reasoning_action_fraction requires "
                    "task type 1 to have action_only as its base route"
                )

        concrete_modes = (
            {route_mode for _, route_mode in task_type_routes}
            if mode == ROUTED
            else {mode}
        )
        if reasoning_action_fraction > 0:
            concrete_modes.add(REASONING_ACTION)
        if mode == ACTION_ONLY:
            if enabled != (1,):
                raise ValueError(
                    f"Dataset '{dataset_name}' action_only protocol currently "
                    "supports enabled_task_types: [1] only"
                )
            if not {2, 3}.issubset(deferred):
                raise ValueError(
                    f"Dataset '{dataset_name}' action_only protocol must explicitly "
                    "record task types 2 and 3 in deferred_task_types"
                )
            if acknowledged:
                raise ValueError(
                    f"Dataset '{dataset_name}' action_only protocol must not set "
                    "acknowledge_privileged_action_conditioning"
                )
        elif mode == LEGACY_JOINT and not acknowledged:
            raise ValueError(
                f"Dataset '{dataset_name}' legacy_joint exposes annotation answers "
                "while training actions. Set "
                "acknowledge_privileged_action_conditioning: true only for a "
                "deliberately named ablation."
            )

        if mode == ROUTED and acknowledged:
            raise ValueError(
                f"Dataset '{dataset_name}' routed protocol cannot include the "
                "legacy privileged-conditioning acknowledgement"
            )
        if mode in {
            REASONING_ONLY,
            REASONING_ACTION,
            INVERSE_DYNAMICS_JOINT,
        } and acknowledged:
            raise ValueError(
                f"Dataset '{dataset_name}' {mode} protocol cannot include the "
                "legacy privileged-conditioning acknowledgement"
            )

        if concrete_modes.intersection(
            {REASONING_ONLY, REASONING_ACTION, INVERSE_DYNAMICS_JOINT}
        ):
            if reasoning_text_format != "natural_language":
                raise ValueError(
                    f"Dataset '{dataset_name}' reasoning supervision must declare "
                    "reasoning_text_format: natural_language; FAST/action-token "
                    "targets are not part of this protocol"
                )
            if frame_end_semantics != ACTION_HORIZON_FRAME_END:
                raise ValueError(
                    f"Dataset '{dataset_name}' reasoning supervision must declare "
                    f"frame_end_semantics: {ACTION_HORIZON_FRAME_END}. This binds "
                    "the text and future image to the runtime action chunk instead "
                    "of the legacy inclusive-observation window."
                )

        if REASONING_ACTION in concrete_modes:
            if reasoning_action_inference != "generate_then_action":
                raise ValueError(
                    f"Dataset '{dataset_name}' reasoning_action must declare "
                    "reasoning_action_inference: generate_then_action"
                )
            routed_reasoning_action_types = {
                task_type
                for task_type, route_mode in task_type_routes
                if route_mode == REASONING_ACTION
            }
            if reasoning_action_fraction > 0:
                routed_reasoning_action_types.add(1)
            reasoning_action_types = (
                routed_reasoning_action_types
                if mode == ROUTED
                else set(enabled)
            )
            if reasoning_action_types != {1}:
                raise ValueError(
                    f"Dataset '{dataset_name}' reasoning_action currently permits "
                    "task type 1 only. Types 2/3 contain future observations and "
                    "must never supervise the current action head."
                )
            if mode != ROUTED and not {2, 3}.issubset(deferred):
                raise ValueError(
                    f"Dataset '{dataset_name}' reasoning_action must explicitly "
                    "defer future-frame task types 2 and 3"
                )

        if INVERSE_DYNAMICS_JOINT in concrete_modes:
            routed_inverse_types = {
                task_type
                for task_type, route_mode in task_type_routes
                if route_mode == INVERSE_DYNAMICS_JOINT
            }
            inverse_types = (
                routed_inverse_types if mode == ROUTED else set(enabled)
            )
            if not inverse_types or not inverse_types.issubset({2, 3}):
                raise ValueError(
                    f"Dataset '{dataset_name}' inverse_dynamics_joint permits "
                    "future-frame task types 2 and/or 3 only"
                )
            if reasoning_action_inference is not None:
                raise ValueError(
                    f"Dataset '{dataset_name}' inverse_dynamics_joint is a "
                    "two-frame inverse-dynamics objective, not "
                    "generate_then_action; remove reasoning_action_inference"
                )

        if mode == REASONING_ONLY and not set(enabled).issubset({1, 2, 3}):
            raise ValueError(
                f"Dataset '{dataset_name}' reasoning_only has unsupported task "
                f"types {sorted(set(enabled) - {1, 2, 3})}"
            )

        if mode == ROUTED:
            for task_type, route_mode in task_type_routes:
                if route_mode == ACTION_ONLY and task_type != 1:
                    raise ValueError(
                        f"Dataset '{dataset_name}' routes future-frame task type "
                        f"{task_type} to action_only; only task type 1 may train "
                        "actions"
                    )
                if route_mode == REASONING_ONLY and task_type not in {1, 2, 3}:
                    raise ValueError(
                        f"Dataset '{dataset_name}' routes unsupported task type "
                        f"{task_type} to reasoning_only"
                    )
                if (
                    route_mode == INVERSE_DYNAMICS_JOINT
                    and task_type not in {2, 3}
                ):
                    raise ValueError(
                        f"Dataset '{dataset_name}' routes task type {task_type} "
                        "to inverse_dynamics_joint; only types 2/3 are valid"
                    )

        return cls(
            mode=mode,
            enabled_task_types=enabled,
            deferred_task_types=deferred,
            acknowledge_privileged_action_conditioning=acknowledged,
            task_type_routes=task_type_routes,
            reasoning_text_format=reasoning_text_format,
            reasoning_text_contract=reasoning_text_contract,
            reasoning_action_inference=reasoning_action_inference,
            frame_end_semantics=frame_end_semantics,
            reasoning_action_fraction=reasoning_action_fraction,
            reasoning_action_seed=reasoning_action_seed,
        )

    @property
    def mode_id(self) -> int:
        if self.mode == ROUTED:
            raise ValueError(
                "A routed annotation protocol has no single mode_id; use "
                "mode_id_for_task_type()"
            )
        return SUPERVISION_MODE_IDS[self.mode]

    @property
    def exposes_annotation_answer(self) -> bool:
        if self.mode == ROUTED:
            return self.reasoning_action_fraction > 0 or any(
                self._mode_exposes_answer(route_mode)
                for _, route_mode in self.task_type_routes
            )
        return self._mode_exposes_answer(self.mode)

    @staticmethod
    def _mode_exposes_answer(mode: str) -> bool:
        return mode in {
            LEGACY_JOINT,
            REASONING_ONLY,
            REASONING_ACTION,
            INVERSE_DYNAMICS_JOINT,
        }

    @staticmethod
    def _mode_supervises_action(mode: str) -> bool:
        return mode in {
            ACTION_ONLY,
            LEGACY_JOINT,
            REASONING_ACTION,
            INVERSE_DYNAMICS_JOINT,
        }

    def mode_for_task_type(self, task_type: int) -> str:
        task_type = int(task_type)
        if task_type not in self.enabled_task_types:
            raise ValueError(
                f"Task type {task_type} is not enabled by supervision mode "
                f"{self.mode!r}"
            )
        if self.mode != ROUTED:
            return self.mode
        return dict(self.task_type_routes)[task_type]

    def mode_for_record(
        self,
        task_type: int,
        *,
        dataset: str,
        episode_id: int,
        frame_start: int,
    ) -> str:
        """Resolve the supervision route for one immutable annotation row.

        A configured fraction deterministically promotes a subset of type-1
        rows from the base ``action_only`` route to ``reasoning_action``.  SHA256
        keeps the selection identical across Python processes, DDP ranks and
        epochs without rewriting the source JSONL.
        """
        base_mode = self.mode_for_task_type(task_type)
        if (
            int(task_type) != 1
            or base_mode != ACTION_ONLY
            or self.reasoning_action_fraction <= 0
        ):
            return base_mode
        if self.reasoning_action_fraction >= 1:
            return REASONING_ACTION
        identity = (
            f"{self.reasoning_action_seed}\0{dataset}\0{int(episode_id)}\0"
            f"{int(frame_start)}\0{int(task_type)}"
        ).encode("utf-8")
        value = int.from_bytes(hashlib.sha256(identity).digest()[:8], "big")
        threshold = int(self.reasoning_action_fraction * (1 << 64))
        return REASONING_ACTION if value < threshold else base_mode

    def mode_id_for_record(
        self,
        task_type: int,
        *,
        dataset: str,
        episode_id: int,
        frame_start: int,
    ) -> int:
        return SUPERVISION_MODE_IDS[
            self.mode_for_record(
                task_type,
                dataset=dataset,
                episode_id=episode_id,
                frame_start=frame_start,
            )
        ]

    def mode_id_for_task_type(self, task_type: int) -> int:
        return SUPERVISION_MODE_IDS[self.mode_for_task_type(task_type)]

    def exposes_answer_for_task_type(self, task_type: int) -> bool:
        return self._mode_exposes_answer(self.mode_for_task_type(task_type))

    def supervises_action_for_task_type(self, task_type: int) -> bool:
        return self._mode_supervises_action(self.mode_for_task_type(task_type))

    def exposes_answer_for_mode(self, mode: str) -> bool:
        return self._mode_exposes_answer(mode)

    def supervises_action_for_mode(self, mode: str) -> bool:
        return self._mode_supervises_action(mode)

    def as_dict(self) -> dict[str, Any]:
        if self.mode == ROUTED:
            assistant_policy = "per_task_route"
            lm_label_policy = "per_task_route"
            action_target_policy = "per_task_route"
            mode_id = None
        else:
            exposes_answer = self._mode_exposes_answer(self.mode)
            assistant_policy = (
                "annotation_answer" if exposes_answer else "empty_assistant"
            )
            lm_label_policy = (
                "assistant_answer" if exposes_answer else "all_ignore_index"
            )
            action_target_policy = (
                "continuous_action"
                if self._mode_supervises_action(self.mode)
                else "masked"
            )
            mode_id = self.mode_id
        return {
            "mode": self.mode,
            "mode_id": mode_id,
            "enabled_task_types": list(self.enabled_task_types),
            "deferred_task_types": list(self.deferred_task_types),
            "assistant_policy": assistant_policy,
            "lm_label_policy": lm_label_policy,
            "action_target_policy": action_target_policy,
            "routes": {
                str(task_type): {
                    "mode": route_mode,
                    "mode_id": SUPERVISION_MODE_IDS[route_mode],
                    "assistant_policy": (
                        "annotation_answer"
                        if self._mode_exposes_answer(route_mode)
                        else "empty_assistant"
                    ),
                    "lm_label_policy": (
                        "assistant_answer"
                        if self._mode_exposes_answer(route_mode)
                        else "all_ignore_index"
                    ),
                    "action_target_policy": (
                        "continuous_action"
                        if self._mode_supervises_action(route_mode)
                        else "masked"
                    ),
                }
                for task_type, route_mode in self.task_type_routes
            },
            "reasoning_text_format": self.reasoning_text_format,
            "reasoning_text_contract": self.reasoning_text_contract,
            "reasoning_action_inference": self.reasoning_action_inference,
            "reasoning_action_fraction": self.reasoning_action_fraction,
            "reasoning_action_seed": self.reasoning_action_seed,
            "frame_end_semantics": self.frame_end_semantics,
            "acknowledge_privileged_action_conditioning": (
                self.acknowledge_privileged_action_conditioning
            ),
        }


def _task_type_tuple(
    value: Any,
    *,
    field: str,
    dataset_name: str,
    allow_empty: bool = False,
) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or (not value and not allow_empty):
        raise ValueError(
            f"Dataset '{dataset_name}' annotation_supervision.{field} must be a "
            f"{'list' if allow_empty else 'non-empty list'}"
        )
    values: list[int] = []
    for item in value:
        if isinstance(item, bool):
            raise ValueError(
                f"Dataset '{dataset_name}' {field} contains boolean {item!r}"
            )
        try:
            task_type = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Dataset '{dataset_name}' {field} contains non-integer {item!r}"
            ) from exc
        if task_type <= 0:
            raise ValueError(
                f"Dataset '{dataset_name}' {field} contains invalid task type "
                f"{task_type}; task types are positive integers"
            )
        values.append(task_type)
    if len(values) != len(set(values)):
        raise ValueError(
            f"Dataset '{dataset_name}' annotation_supervision.{field} contains "
            "duplicates"
        )
    return tuple(sorted(values))


def _parse_routes(
    value: Any,
    *,
    dataset_name: str,
) -> tuple[tuple[int, str], ...]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(
            f"Dataset '{dataset_name}' annotation_supervision.routes must be a "
            "non-empty mapping from supervision mode to task-type list"
        )
    routes: dict[int, str] = {}
    for raw_mode, raw_task_types in value.items():
        route_mode = str(raw_mode).strip()
        if route_mode not in _ROUTABLE_MODES:
            raise ValueError(
                f"Dataset '{dataset_name}' routed mode {route_mode!r} is not one "
                f"of {sorted(_ROUTABLE_MODES)}"
            )
        task_types = _task_type_tuple(
            raw_task_types,
            field=f"routes.{route_mode}",
            dataset_name=dataset_name,
        )
        for task_type in task_types:
            previous = routes.get(task_type)
            if previous is not None:
                raise ValueError(
                    f"Dataset '{dataset_name}' routes task type {task_type} to "
                    f"both {previous!r} and {route_mode!r}"
                )
            routes[task_type] = route_mode
    return tuple(sorted(routes.items()))
