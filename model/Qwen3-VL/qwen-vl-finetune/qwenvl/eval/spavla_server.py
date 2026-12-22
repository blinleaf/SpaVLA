#!/usr/bin/env python3
"""Unified SpaVLA TCP inference server for SimplerEnv, SimplerEnv-Spatial, and LIBERO.

Supports two inference modes:
  - ``first_frame_fixed`` (default for SimplerEnv-Spatial): generates a spatial
    target/destination answer on the first frame of each episode, caches it for
    the episode, and conditions subsequent action chunks on the QA turns.
  - ``action_only`` (default for standard SimplerEnv VM/VA & WidowX): directly
    samples action chunks conditioned on the instruction.

The server decodes actions using JSON quantiles or the Google Robot BF16
table. The table maps normalized predictions to controller actions using
the training and inference quantiles. See scripts/prepare_google_action_table.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import socket
import threading
from typing import Any

import numpy as np
from PIL import Image
import torch

from qwenvl.data.data_processor import DataCollatorForSupervisedDataset
from qwenvl.data.lerobot.action_inputs import (
    build_action_model_inputs,
    build_spatial_action_turns,
)
from qwenvl.eval.local_protocol import recv_message, send_message
from qwenvl.eval.inference_spavla import DEFAULT_AE_CFG, load_spavla_model
from qwenvl.eval.spatial_answer_action import VLM_INPUT_KEYS, generate_answer_then_action


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_action_bounds(stats_path: Path, norm_mode: str) -> tuple[np.ndarray, np.ndarray]:
    doc = json.loads(stats_path.read_text(encoding="utf-8"))
    stats_block = doc.get("statistics") if isinstance(doc.get("statistics"), dict) else doc
    act = stats_block.get("action") or {}
    if norm_mode == "q99":
        low = np.asarray(act["q01"], dtype=np.float64)
        high = np.asarray(act["q99"], dtype=np.float64)
    elif norm_mode == "min_max":
        low = np.asarray(act["min"], dtype=np.float64)
        high = np.asarray(act["max"], dtype=np.float64)
    else:
        raise ValueError(f"Unsupported norm_mode={norm_mode!r}")
    if low.shape != (7,) or high.shape != (7,) or not np.all(high > low):
        raise ValueError(f"Invalid 7-DoF action bounds in {stats_path}: low={low}, high={high}")
    return low, high


def load_action_stats(stats_path: Path, norm_mode: str):
    """Load either plain JSON bounds or a complete BF16-to-FP32 action table."""
    if stats_path.suffix != ".npz":
        low, high = load_action_bounds(stats_path, norm_mode)
        return low, high, None
    if norm_mode != "q99":
        raise ValueError("The Google Spatial table requires q99 normalization")
    with np.load(stats_path, allow_pickle=False) as stats:
        if stats["format_version"].item() != 1:
            raise ValueError("Unknown BF16 action table version")
        bounds, table = stats["bounds"], stats["values"]
    if bounds.shape != (2, 7) or not np.isfinite(bounds).all() or not (bounds[0] < bounds[1]).all():
        raise ValueError("Invalid BF16 action table bounds")
    if table.shape != (65536, 7) or table.dtype != np.float32 or not np.isfinite(table).all():
        raise ValueError("Expected 65,536 finite FP32 rows with seven action coordinates")
    return bounds[0], bounds[1], table


def unnormalize_actions(
    chunk: np.ndarray, low: np.ndarray, high: np.ndarray, table: np.ndarray | None = None
) -> np.ndarray:
    if table is not None:
        # The model casts BF16 predictions to FP32 before copying them to CPU.
        # Exact BF16 values have zeroes in the lower 16 bits.
        if chunk.dtype != np.float32 or chunk.shape[-1] != 7 or not np.isfinite(chunk).all():
            raise ValueError("Expected seven finite BF16 predictions cast to FP32")
        bits = chunk.view(np.uint32)
        if (bits & 0xffff).any():
            raise ValueError("For non-BF16 predictions, pass JSON action bounds")
        return table[bits >> 16, np.arange(7)]
    return (chunk.astype(np.float64) + 1.0) / 2.0 * (high - low) + low


def move_vlm_inputs(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    float_keys = {"pixel_values", "vggt_images"}
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if k not in VLM_INPUT_KEYS or v is None:
            continue
        if torch.is_tensor(v):
            v = v.to(device=device, dtype=torch.bfloat16) if k in float_keys else v.to(device=device)
        out[k] = v
    return out


class SpaVLAServer:
    def __init__(
        self,
        *,
        flow_model: Any,
        processor: Any,
        action_low: np.ndarray,
        action_high: np.ndarray,
        horizon: int = 16,
        execution_steps: int = 4,
        include_state: bool = False,
        default_answer_mode: str = "first_frame_fixed",
        base_seed: int = 20260810,
        device: torch.device,
        action_table: np.ndarray | None = None,
    ) -> None:
        self.flow_model = flow_model
        self.processor = processor
        self.collator = DataCollatorForSupervisedDataset(processor.tokenizer)
        self.action_low = action_low
        self.action_high = action_high
        self.action_table = action_table
        self.horizon = horizon
        self.execution_steps = execution_steps
        self.include_state = include_state
        self.default_answer_mode = default_answer_mode
        self.answer_mode = default_answer_mode
        self.base_seed = base_seed
        self.device = device

        self.episode_index = 0
        self.cached_answer: str | None = None
        self.last_instruction: str | None = None
        self.lock = threading.Lock()

    def reset_episode(self, explicit_seed: int | None = None, answer_mode: str | None = None) -> dict[str, Any]:
        ep = self.episode_index
        seed = int(explicit_seed) if explicit_seed is not None else (self.base_seed + ep)
        seed_everything(seed)
        self.episode_index += 1
        self.cached_answer = None
        self.last_instruction = None
        if answer_mode is not None:
            if answer_mode not in ("action_only", "first_frame_fixed"):
                raise ValueError(f"Unsupported answer_mode={answer_mode!r}")
            self.answer_mode = answer_mode
        else:
            self.answer_mode = self.default_answer_mode
        return {"status": "ok", "episode_index": ep, "inference_seed": seed, "answer_mode": self.answer_mode}

    def _build_state_tensor(self, robot_state: Any) -> torch.Tensor:
        vec = (
            np.asarray(robot_state, dtype=np.float32).reshape(-1)
            if (self.include_state and robot_state is not None)
            else np.zeros(8, dtype=np.float32)
        )
        max_state = int(self.flow_model.action_config.max_state_dim)
        padded = np.zeros((1, max_state), dtype=np.float32)
        padded[0, : min(len(vec), max_state)] = vec[:max_state]
        return torch.from_numpy(padded).to(device=self.device, dtype=torch.bfloat16)

    @torch.no_grad()
    def predict(self, images: list[Image.Image], instruction: str, robot_state: Any) -> dict[str, Any]:
        if self.last_instruction is not None and instruction != self.last_instruction:
            self.cached_answer = None
        self.last_instruction = instruction
        state_tensor = self._build_state_tensor(robot_state)

        answer_generated = False
        if self.answer_mode == "first_frame_fixed":
            if self.cached_answer is None:
                result = generate_answer_then_action(
                    flow_model=self.flow_model,
                    processor=self.processor,
                    image=images[0],
                    question=instruction,
                    robot_state=state_tensor,
                    action_instruction=None,
                    max_new_tokens=128,
                )
                self.cached_answer = result["answer"]
                norm_act = result["normalized_actions"]
                answer_generated = True
                chunk = norm_act[0, : self.horizon, :7].to(torch.float32).cpu().numpy()
            else:
                turns = build_spatial_action_turns(
                    instruction=None,
                    question=instruction,
                    answer=self.cached_answer,
                )
                sample = build_action_model_inputs(
                    images=images,
                    prompt=instruction,
                    processor=self.processor,
                    assistant_text="",
                    supervise_assistant=False,
                    conversation_turns=turns,
                )
                vlm_inputs = move_vlm_inputs(self.collator([sample]), self.device)
                pred = self.flow_model.sample_actions(vlm_inputs, state_tensor)
                chunk = pred[0, : self.horizon, :7].to(torch.float32).cpu().numpy()
            answer_text = self.cached_answer or ""
        else:
            sample = build_action_model_inputs(
                images=images,
                prompt=instruction,
                processor=self.processor,
                assistant_text="",
                supervise_assistant=False,
            )
            vlm_inputs = move_vlm_inputs(self.collator([sample]), self.device)
            pred = self.flow_model.sample_actions(vlm_inputs, state_tensor)
            chunk = pred[0, : self.horizon, :7].to(torch.float32).cpu().numpy()
            answer_text = ""

        unnorm = unnormalize_actions(chunk, self.action_low, self.action_high, self.action_table)
        return {
            "actions": unnorm[: self.execution_steps].tolist(),
            "answer": answer_text,
            "answer_mode": self.answer_mode,
            "answer_generated": answer_generated,
        }


def parse_images(req: dict[str, Any]) -> list[Image.Image]:
    if "images" in req and isinstance(req["images"], (list, tuple)):
        raw_list = req["images"]
    else:
        raw_list = [req["image"]]
    out: list[Image.Image] = []
    for img in raw_list:
        pil = img.convert("RGB") if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img)).convert("RGB")
        out.append(pil)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="SpaVLA policy directory")
    parser.add_argument("--config-dir", help="Released model directory for a fine-tuned policy")
    parser.add_argument(
        "--action-config",
        default=DEFAULT_AE_CFG,
        help="Path to action expert YAML config",
    )
    parser.add_argument("--stats", required=True, help="JSON action bounds or the Google Spatial BF16 .npz table")
    parser.add_argument("--norm-mode", choices=("q99", "min_max"), default="q99")
    parser.add_argument("--answer-mode", choices=("first_frame_fixed", "action_only"), default="first_frame_fixed")
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--execution-steps", type=int, default=4)
    parser.add_argument("--include-state", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5556)
    parser.add_argument("--seed", type=int, default=20260810)
    args = parser.parse_args()

    action_low, action_high, action_table = load_action_stats(Path(args.stats), args.norm_mode)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    flow_model, processor = load_spavla_model(
        checkpoint=args.checkpoint,
        config_dir=args.config_dir,
        ae_cfg_path=args.action_config,
        device=str(device),
    )
    seed_everything(args.seed)

    server = SpaVLAServer(
        flow_model=flow_model,
        processor=processor,
        action_low=action_low,
        action_high=action_high,
        action_table=action_table,
        horizon=args.horizon,
        execution_steps=args.execution_steps,
        include_state=args.include_state,
        default_answer_mode=args.answer_mode,
        base_seed=args.seed,
        device=device,
    )

    health = {
        "status": "ok",
        "action_steps": args.execution_steps,
        "action_dim": 7,
        "horizon": args.horizon,
        "answer_mode": args.answer_mode,
        "norm_mode": args.norm_mode,
        "action_decoder": "bf16_table" if action_table is not None else "bounds",
    }

    def handle_conn(conn: socket.socket, addr: tuple[str, int]) -> None:
        try:
            while True:
                req = recv_message(conn)
                if req is None:
                    break
                msg_type = req.get("type", req.get("command", "predict"))
                with server.lock:
                    if msg_type in ("ping", "describe"):
                        resp = health
                    elif msg_type == "reset":
                        resp = server.reset_episode(
                            explicit_seed=req.get("inference_seed"),
                            answer_mode=req.get("answer_mode"),
                        )
                    elif msg_type == "predict":
                        imgs = parse_images(req)
                        state = req.get("state", req.get("robot_state"))
                        resp = server.predict(imgs, str(req["instruction"]), state)
                    else:
                        resp = {"error": f"Unknown request type: {msg_type!r}"}
                send_message(conn, resp)
        finally:
            conn.close()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((args.host, args.port))
        sock.listen(16)
        print(f"[SpaVLAServer] Listening on {args.host}:{args.port} (mode={args.answer_mode}, steps={args.execution_steps})", flush=True)
        while True:
            client_conn, client_addr = sock.accept()
            threading.Thread(target=handle_conn, args=(client_conn, client_addr), daemon=True).start()


if __name__ == "__main__":
    main()
