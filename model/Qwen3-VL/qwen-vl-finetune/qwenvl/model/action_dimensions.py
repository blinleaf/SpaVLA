"""Action/state feature-dimension contracts shared by training and inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


class ActionDimensionError(ValueError):
    """Raised when data or a checkpoint violates the configured dimensions."""


@dataclass(frozen=True)
class ActionStateDimensionContract:
    """Resolved data and model widths for an action expert."""

    action_dim: int
    state_dim: int
    max_action_dim: int
    max_state_dim: int
    use_padding: bool

    @property
    def action_padding_width(self) -> int:
        return self.max_action_dim - self.action_dim

    @property
    def state_padding_width(self) -> int:
        return self.max_state_dim - self.state_dim


def resolve_action_state_dimensions(
    *,
    action_dim: int,
    state_dim: int,
    configured_max_action_dim: int,
    configured_max_state_dim: int,
    use_padding: bool,
) -> ActionStateDimensionContract:
    """Resolve model widths, making the training switch authoritative."""

    values = {
        "action_dim": action_dim,
        "state_dim": state_dim,
        "configured_max_action_dim": configured_max_action_dim,
        "configured_max_state_dim": configured_max_state_dim,
    }
    for name, value in values.items():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ActionDimensionError(
                f"{name} must be a positive integer, got {value!r}"
            )

    if use_padding:
        if configured_max_action_dim < action_dim:
            raise ActionDimensionError(
                "max_action_dim cannot be smaller than action_dim when feature "
                f"padding is enabled: {configured_max_action_dim} < {action_dim}"
            )
        if configured_max_state_dim < state_dim:
            raise ActionDimensionError(
                "max_state_dim cannot be smaller than state_dim when feature "
                f"padding is enabled: {configured_max_state_dim} < {state_dim}"
            )
        max_action_dim = configured_max_action_dim
        max_state_dim = configured_max_state_dim
    else:
        max_action_dim = action_dim
        max_state_dim = state_dim

    return ActionStateDimensionContract(
        action_dim=action_dim,
        state_dim=state_dim,
        max_action_dim=max_action_dim,
        max_state_dim=max_state_dim,
        use_padding=bool(use_padding),
    )


def validate_checkpoint_action_state_dimensions(
    state_dict: Mapping[str, object],
    *,
    max_action_dim: int,
    max_state_dim: int,
    checkpoint_path: str,
) -> None:
    """Fail before PyTorch reports opaque projection size mismatches."""

    expected_by_suffix_and_axis = {
        "action_in_proj.weight": (max_action_dim, 1),
        "action_out_proj.weight": (max_action_dim, 0),
        "state_proj.weight": (max_state_dim, 1),
    }
    mismatches = []
    for suffix, (expected, axis) in expected_by_suffix_and_axis.items():
        for key, value in state_dict.items():
            if not key.endswith(suffix) or not hasattr(value, "shape"):
                continue
            shape = tuple(value.shape)
            if len(shape) <= axis:
                continue
            actual = int(shape[axis])
            if actual != expected:
                mismatches.append(
                    f"{key} axis {axis}: checkpoint={actual}, model={expected}"
                )

    if mismatches:
        raise ActionDimensionError(
            "Action/state projection widths in the checkpoint do not match the "
            f"resolved contract for {checkpoint_path}: "
            f"{'; '.join(mismatches)}. For a legacy padded checkpoint, pass "
            "--use_action_state_padding True with matching max dimensions; "
            "otherwise reinitialize the action expert."
        )
