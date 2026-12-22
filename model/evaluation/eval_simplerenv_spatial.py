#!/usr/bin/env python3
"""Run one frozen SimplerEnv-Spatial configuration with an RGB policy."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import random
from typing import Any

import gymnasium as gym
import numpy as np
import yaml

import mani_skill2_real2sim.envs  # noqa: F401
from mani_skill2_real2sim.envs import incremental as _incremental_envs  # noqa: F401
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict


class StickyGripper:
    """Google Robot sticky-15 gripper controller.

    Converts absolute gripper openness (1.0 = open, 0.0 = closed) into the
    relative close-positive command expected by Google Robot controllers,
    using the first value as a reference. Each change while idle starts a
    15-step hold. Inputs during a hold update the reference without queuing.
    """

    def __init__(self, num_repeat: int = 15) -> None:
        self.num_repeat = num_repeat
        self.previous: float | None = None
        self.active: bool = False
        self.repeat: int = 0
        self.command: float = 0.0

    def reset(self) -> None:
        self.previous = None
        self.active = False
        self.repeat = 0
        self.command = 0.0

    def step(self, opened: float) -> float:
        relative = 0.0 if self.previous is None else self.previous - opened
        self.previous = opened
        if abs(relative) > 0.5 and not self.active:
            self.active = True
            self.command = relative
        if self.active:
            self.repeat += 1
            relative = self.command
        if self.repeat >= self.num_repeat:
            self.active = False
            self.repeat = 0
            self.command = 0.0
        return relative


def load_policy(spec: str, policy_kwargs: dict[str, Any] | None = None) -> Any:
    """Instantiate a policy from 'module.path:ClassName'."""
    if ":" not in spec:
        raise ValueError(f"Expected 'module:ClassName' for --policy, got {spec!r}")
    mod_name, cls_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    return cls(**(policy_kwargs or {}))


def get_instruction(env: Any) -> str:
    try:
        return str(env.unwrapped.get_language_instruction())
    except AttributeError:
        return str(env.get_wrapper_attr("get_language_instruction")())


def format_env_action(
    policy_output: Any,
    gripper_mode: str,
    sticky: StickyGripper,
) -> np.ndarray:
    """Normalize policy output (7-DoF array or SimplerEnv (raw, action_dict)) to env vector."""
    if isinstance(policy_output, tuple) and len(policy_output) == 2 and isinstance(policy_output[1], dict):
        raw, act_dict = policy_output
        pos = np.asarray(act_dict["world_vector"], dtype=np.float64).reshape(3)
        rot = np.asarray(act_dict["rot_axangle"], dtype=np.float64).reshape(3)
        g_raw = float(np.asarray(act_dict["gripper"]).item())
        if not np.isfinite(g_raw):
            raise ValueError("Non-finite gripper command")
        if gripper_mode == "sticky":
            # Google Robot policies may already emit relative commands.
            if g_raw not in (-1.0, 1.0) or (
                isinstance(raw, dict) and "gripper_closedness_action" in raw
            ):
                raise ValueError(
                    "Expected signed absolute gripper state in action_dict. "
                    "Return a 7D action with absolute openness (0 closed, 1 open) "
                    "before converting to relative commands or applying a hold."
                )
            opened = 1.0 if g_raw > 0.0 else 0.0
            gripper = sticky.step(opened)
        else:
            gripper = g_raw
        return np.concatenate([pos, rot, [gripper]])

    vec = np.asarray(policy_output, dtype=np.float64).reshape(-1)
    if not np.isfinite(vec).all():
        raise ValueError("Non-finite policy command")
    if vec.shape[0] != 7:
        raise ValueError(f"Expected 7-DoF action vector, got shape {vec.shape}")
    pos = vec[:3]
    rot = vec[3:6]
    g_val = float(vec[6])
    if gripper_mode == "sticky":
        opened = 1.0 if g_val > 0.5 else 0.0
        gripper = sticky.step(opened)
    elif gripper_mode == "binary":
        gripper = 1.0 if g_val > 0.5 else -1.0
    else:
        gripper = g_val
    return np.concatenate([pos, rot, [gripper]])


def run_task(
    task_cfg: dict[str, Any],
    policy: Any,
    out_dir: Path,
    max_steps_override: int | None = None,
    max_episodes_override: int | None = None,
    renderer_device: str | None = None,
    policy_id: str | None = None,
) -> Path:
    params = task_cfg["params"]
    subname = task_cfg["subname"]
    seed = int(params["seed"])
    init_cfg = params.get("init_config") or {}
    if "obj_episode_range" in init_cfg:
        ep_start, ep_end = int(init_cfg["obj_episode_range"][0]), int(init_cfg["obj_episode_range"][1])
        episode_ids = list(range(ep_start, ep_end))
    else:
        n_eps = int(task_cfg.get("episodes_per_task", 24))
        episode_ids = list(range(n_eps))

    if max_episodes_override is not None:
        episode_ids = episode_ids[:max_episodes_override]

    max_steps = max_steps_override or int(params.get("max_episode_steps", 120))
    early_stop = params.get("success_mode", "early_stop") == "early_stop"
    gripper_mode = params.get("gripper_mode", "sticky")

    make_kwargs: dict[str, Any] = {
        "obs_mode": "rgbd",
        "max_episode_steps": max_steps,
        **(params.get("env_build_kwargs") or {}),
    }
    if params.get("control_mode"):
        make_kwargs["control_mode"] = params["control_mode"]
    if params.get("scene_name"):
        make_kwargs["scene_name"] = params["scene_name"]
    if renderer_device:
        make_kwargs["renderer_kwargs"] = {**(make_kwargs.get("renderer_kwargs") or {}), "device": renderer_device}

    episodes_out: list[dict[str, Any]] = []
    sticky = StickyGripper(num_repeat=15)

    for ep_idx in episode_ids:
        ep_seed = seed + ep_idx
        random.seed(ep_seed)
        np.random.seed(ep_seed)
        sticky.reset()

        env = gym.make(params["env_name"], **make_kwargs)
        try:
            options = {
                "robot_init_options": {
                    "init_xy": [init_cfg.get("robot_x", [0])[0], init_cfg.get("robot_y", [0])[0]],
                    "init_rot_quat": init_cfg.get("robot_rot_quat", [0, 0, 0, 1]),
                },
                "obj_init_options": {"episode_id": ep_idx},
            }
            obs, _ = env.reset(seed=ep_seed, options=options)
            instruction = get_instruction(env)
            if hasattr(policy, "reset_with_seed"):
                policy.reset_with_seed(instruction, ep_seed)
            else:
                policy.reset(instruction)

            ep_success = False
            steps_run = 0
            for _ in range(max_steps):
                instruction = get_instruction(env)
                image = get_image_from_maniskill2_obs_dict(env, obs)
                policy_out = policy.step(image, instruction)
                env_action = format_env_action(policy_out, gripper_mode=gripper_mode, sticky=sticky)
                env_action = env_action.astype(np.float32, copy=False)
                if not np.isfinite(env_action).all():
                    raise ValueError(f"Non-finite action in {subname}, episode {ep_idx}")
                obs, _, terminated, truncated, info = env.step(env_action)
                steps_run += 1

                if bool(info.get("success", terminated)):
                    ep_success = True
                    if early_stop:
                        break
                if truncated or terminated:
                    break
        finally:
            env.close()

        episodes_out.append({
            "episode_id": ep_idx,
            "seed": ep_seed,
            "steps": steps_run,
            "success": ep_success,
            "metrics": {"success": ep_success},
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    agg_path = out_dir / f"{subname}_seed{seed}_aggregate.json"
    agg_payload = {
        "config": {
            "subname": subname,
            "policy": policy_id,
            "max_episode_steps": max_steps,
            "episode_limit": max_episodes_override,
            "seed": seed,
            "env_name": params["env_name"],
            "params": {"seed": seed},
        },
        "tasks": [
            {
                "name": params.get("task_name", subname),
                "episodes": episodes_out,
            }
        ],
    }
    agg_path.write_text(json.dumps(agg_payload, indent=2) + "\n")
    return agg_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to configs/simplerenv_spatial/google20_seed*.yaml")
    parser.add_argument("--policy", required=True, help="Policy class path 'module:ClassName'")
    parser.add_argument("--policy-kwargs", default="{}", help="JSON dict of kwargs passed to policy constructor")
    parser.add_argument("--out-dir", required=True, help="Directory to write *_aggregate.json results")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_episode_steps (e.g. for smoke tests)")
    parser.add_argument("--max-episodes", type=int, default=None, help="Cap episodes per task (e.g. for smoke tests)")
    parser.add_argument("--renderer-device", default=None, help="Optional SAPIEN renderer device, e.g. 'cuda:0'")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    if any(x is not None and x < 1 for x in (args.max_episodes, args.max_steps)):
        parser.error("Episode and step limits must be positive")
    policy_kwargs = json.loads(args.policy_kwargs)
    policy = load_policy(args.policy, policy_kwargs=policy_kwargs)
    out_dir = Path(args.out_dir)

    if any(out_dir.glob("*_aggregate.json")):
        parser.error(f"Use a fresh output directory: {out_dir}")
    for idx, task_cfg in enumerate(cfg["benchmarks"], 1):
        agg = run_task(
            task_cfg,
            policy,
            out_dir,
            max_steps_override=args.max_steps,
            max_episodes_override=args.max_episodes,
            renderer_device=args.renderer_device,
            policy_id=args.policy,
        )
        print(f"[{idx:02d}/{len(cfg['benchmarks'])}] {task_cfg['subname']} -> {agg}")


if __name__ == "__main__":
    main()
