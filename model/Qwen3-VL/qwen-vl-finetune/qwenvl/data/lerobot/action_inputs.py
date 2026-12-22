"""Canonical SpaVLA action input construction for training and inference."""

from __future__ import annotations

from typing import Sequence

import torch
from PIL import Image

from qwenvl.data.data_processor import (
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
    load_aligned_images_from_pil,
)
from qwenvl.data.rope2d import get_rope_index_3


# Qwen3-VL chat-template token IDs used by the existing training pipeline.
# Keep these public because inference must enforce the exact same assistant-turn
# boundary as training instead of relying on a possibly broader generation
# config (some checkpoints also list the padding token as an EOS token).
ASSISTANT_ROLE_TOKEN_ID = 77091
CHAT_END_TOKEN_ID = 151645
CHAT_START_TOKEN_ID = 151644
CHAT_NEWLINE_TOKEN_ID = 198


def build_spatial_action_turns(*, instruction=None, question=None, answer=None, n_images=1):
    """Each current-time camera occurs once, all within the same sample/scene."""
    if type(n_images) is not int or not 1 <= n_images <= 3:
        raise ValueError("Spatial robot turns require 1--3 synchronized camera views")
    image_indices = list(range(n_images))
    if question is None:
        if answer is not None or not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Direct action requires an instruction and no answer")
        turns = [{"role": "user", "text": instruction, "image_indices": image_indices}]
    else:
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("QA-conditioned action requires a nonempty answer")
        turns = [{"role": "user", "text": question, "image_indices": image_indices},
                 {"role": "assistant", "text": answer, "supervise": True}]
        if instruction is None:
            return turns
        turns.append({"role": "user", "text": instruction})
    turns.append({"role": "assistant", "text": "", "supervise": False})
    return turns


def build_robot_chat_messages(turns: Sequence[dict], n_images: int) -> list[dict]:
    """Serialize explicit robot conversation turns without flattening QA history.

    Images are assigned to user turns by image_indices, in their actual flattened
    image order. All images still belong to one sample/scene. ``supervise`` is
    label metadata, not text shown to the model.
    """
    if n_images < 1 or not turns:
        raise ValueError("Robot conversation requires images and at least one turn")
    messages, used_images = [], []
    for index, turn in enumerate(turns):
        expected_role = "user" if index % 2 == 0 else "assistant"
        if turn.get("role") != expected_role:
            raise ValueError(f"Robot turn {index} must have role {expected_role}")
        text = turn.get("text")
        if not isinstance(text, str) or (expected_role == "user" and not text.strip()):
            raise ValueError(f"Robot turn {index} has invalid text")
        if not text.strip() and index != len(turns) - 1:
            raise ValueError("Only the final action-only assistant turn may be empty")
        if any(token in text for token in
               ("<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|vision_start|>")):
            raise ValueError("Robot text must not contain chat/image control tokens")
        image_indices = turn.get("image_indices", [])
        if not isinstance(image_indices, (list, tuple)):
            raise ValueError("image_indices must be a list of integer indices")
        if image_indices and expected_role != "user":
            raise ValueError("Images may appear only in user turns")
        if any(type(i) is not int or not 0 <= i < n_images for i in image_indices):
            raise ValueError("Robot conversation image index out of range")
        used_images.extend(image_indices)
        content = [{"type": "image", "image": Image.new("RGB", (56, 56), (128, 128, 128))}
                   for _ in image_indices]
        content.append({"type": "text", "text": text})
        messages.append({"role": expected_role, "content": content})
    if used_images != list(range(n_images)):
        raise ValueError("Robot conversation must reference every supplied image once, in order")
    return messages


def _conversation_assistant_labels(input_ids: torch.Tensor, turns: Sequence[dict]) -> torch.Tensor:
    """Supervise selected nonempty assistant turns, including exact terminators."""
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    ids = input_ids[0].tolist()
    boundary = [CHAT_START_TOKEN_ID, ASSISTANT_ROLE_TOKEN_ID, CHAT_NEWLINE_TOKEN_ID]
    starts = [i for i in range(len(ids) - 2) if ids[i:i + 3] == boundary]
    assistants = [turn for turn in turns if turn["role"] == "assistant"]
    if len(starts) != len(assistants):
        raise ValueError("Tokenizer assistant boundaries do not match robot conversation")
    for start, turn in zip(starts, assistants):
        answer_start = start + 3
        try:
            end = ids.index(CHAT_END_TOKEN_ID, answer_start)
        except ValueError as error:
            raise ValueError("Robot assistant turn lacks <|im_end|>") from error
        if end + 1 >= len(ids) or ids[end + 1] != CHAT_NEWLINE_TOKEN_ID:
            raise ValueError("Robot assistant turn must end in <|im_end|> and newline")
        if bool(turn.get("supervise", True)) and turn["text"].strip():
            labels[0, answer_start:end + 2] = input_ids[0, answer_start:end + 2]
    return labels


def build_action_messages(
    prompt: str,
    n_images: int,
    *,
    assistant_text: str = "",
) -> list[dict]:
    """Build the exact two-turn chat used by both training and inference.

    An empty assistant turn is intentional for action-only samples: it preserves
    the chat-template boundary that the action expert was trained against while
    introducing no answer token into the conditioning context.
    """
    if n_images <= 0:
        raise ValueError(f"Action input requires at least one image, got {n_images}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Action input prompt must be a non-empty string")
    if not isinstance(assistant_text, str):
        raise TypeError("assistant_text must be a string")

    dummy_image = Image.new("RGB", (56, 56), color=(128, 128, 128))
    user_content = [
        {"type": "image", "image": dummy_image} for _ in range(n_images)
    ]
    user_content.append({"type": "text", "text": prompt})
    return [
        {"role": "user", "content": user_content},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": assistant_text}],
        },
    ]


def build_action_model_inputs(
    *,
    images: Sequence[Image.Image],
    prompt: str,
    processor,
    assistant_text: str = "",
    supervise_assistant: bool = False,
    exclude_assistant_from_action: bool = False,
    conversation_turns: Sequence[dict] | None = None,
) -> dict[str, torch.Tensor | list[int]]:
    """Create aligned Qwen/VGGT inputs with deterministic LM/action policies.

    ``exclude_assistant_from_action`` is used only by two-frame inverse
    dynamics rows.  The VLM still sees the complete teacher-forced answer and
    receives normal LM labels, while the action expert may attend only to the
    prefix ending immediately before the assistant role token.
    """
    images = list(images)
    if conversation_turns is None:
        messages = build_action_messages(prompt, len(images), assistant_text=assistant_text)
    else:
        if exclude_assistant_from_action:
            raise ValueError("Robot conversations require full-answer action context")
        messages = build_robot_chat_messages(conversation_turns, len(images))
        if messages[-1]["role"] != "assistant":
            raise ValueError("Action training context must end with an assistant turn")
    vggt_images, qwen_image_tensors, grid_thw_list = (
        load_aligned_images_from_pil(images)
    )
    if vggt_images is None or not qwen_image_tensors:
        raise ValueError("No image survived aligned Qwen/VGGT preprocessing")

    full_result = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    merge_size = int(getattr(processor.image_processor, "merge_size", 2))
    data_dict = _build_visual_tokens(
        full_result=full_result,
        qwen_image_tensors=qwen_image_tensors,
        grid_thw_list=grid_thw_list,
        vggt_images=vggt_images,
        n_images=len(images),
        merge_size=merge_size,
    )

    input_ids = data_dict["input_ids"]
    if supervise_assistant:
        labels = (_assistant_labels(input_ids) if conversation_turns is None
                  else _conversation_assistant_labels(input_ids, conversation_turns))
    else:
        labels = torch.full_like(input_ids, IGNORE_INDEX)
    data_dict["labels"] = labels
    data_dict["action_context_mask"] = _action_context_mask(
        input_ids,
        exclude_assistant=bool(exclude_assistant_from_action),
    )

    seq_len = input_ids.size(1)
    position_ids, _ = get_rope_index_3(
        merge_size,
        input_ids,
        image_grid_thw=data_dict["image_grid_thw"],
        video_grid_thw=None,
        second_per_grid_ts=None,
    )
    data_dict["position_ids"] = position_ids
    data_dict["attention_mask"] = [seq_len]
    return data_dict


def build_reasoning_generation_inputs(
    *,
    images: Sequence[Image.Image],
    prompt: str,
    processor,
    conversation_turns: Sequence[dict] | None = None,
) -> dict[str, torch.Tensor | list[int]]:
    """Build the user-only prefix used by generate-then-action inference.

    This shares the exact aligned Qwen/VGGT image preprocessing with action
    training, but ends at the assistant generation boundary instead of adding a
    teacher-forced answer.  The generated text is subsequently rebuilt through
    :func:`build_action_model_inputs` before the action expert runs.
    """

    images = list(images)
    if not images:
        raise ValueError("Reasoning generation requires at least one image")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Reasoning generation prompt must be non-empty")

    dummy_image = Image.new("RGB", (56, 56), color=(128, 128, 128))
    messages = [
        {
            "role": "user",
            "content": [
                *(
                    {"type": "image", "image": dummy_image}
                    for _ in images
                ),
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if conversation_turns is not None:
        messages = build_robot_chat_messages(conversation_turns, len(images))
        if messages[-1]["role"] != "user":
            raise ValueError("Reasoning generation must end with a user turn")
    vggt_images, qwen_image_tensors, grid_thw_list = (
        load_aligned_images_from_pil(images)
    )
    if vggt_images is None or not qwen_image_tensors:
        raise ValueError("No image survived aligned Qwen/VGGT preprocessing")
    full_result = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    merge_size = int(getattr(processor.image_processor, "merge_size", 2))
    data_dict = _build_visual_tokens(
        full_result=full_result,
        qwen_image_tensors=qwen_image_tensors,
        grid_thw_list=grid_thw_list,
        vggt_images=vggt_images,
        n_images=len(images),
        merge_size=merge_size,
    )
    input_ids = data_dict["input_ids"]
    data_dict["labels"] = torch.full_like(input_ids, IGNORE_INDEX)
    seq_len = input_ids.size(1)
    position_ids, _ = get_rope_index_3(
        merge_size,
        input_ids,
        image_grid_thw=data_dict["image_grid_thw"],
        video_grid_thw=None,
        second_per_grid_ts=None,
    )
    data_dict["position_ids"] = position_ids
    data_dict["attention_mask"] = [seq_len]
    return data_dict


def _assistant_labels(input_ids: torch.Tensor) -> torch.Tensor:
    """Mask every token except complete assistant spans."""
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    ids_list = input_ids[0].tolist()
    position = 0
    while position < len(ids_list):
        if ids_list[position] == ASSISTANT_ROLE_TOKEN_ID:
            answer_start = position + 2
            answer_end = answer_start
            while (
                answer_end < len(ids_list)
                and ids_list[answer_end] != CHAT_END_TOKEN_ID
            ):
                answer_end += 1
            if answer_end < len(ids_list):
                labels[0, answer_start : answer_end + 2] = input_ids[
                    0, answer_start : answer_end + 2
                ]
                position = answer_end
        position += 1
    return labels


def _action_context_mask(
    input_ids: torch.Tensor,
    *,
    exclude_assistant: bool,
) -> torch.Tensor:
    """Return tokens that may become K/V for the continuous action expert."""

    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(
            "action input construction expects input_ids with shape (1, L), "
            f"got {tuple(input_ids.shape)}"
        )
    mask = torch.ones_like(input_ids, dtype=torch.bool)
    if not exclude_assistant:
        return mask
    positions = (input_ids[0] == ASSISTANT_ROLE_TOKEN_ID).nonzero(
        as_tuple=False
    ).flatten()
    if positions.numel() != 1:
        raise ValueError(
            "inverse_dynamics_joint requires exactly one assistant role "
            f"boundary, found {positions.numel()}"
        )
    assistant_start = int(positions[0].item())
    if assistant_start <= 0:
        raise ValueError("assistant role boundary cannot be the first token")
    mask[:, assistant_start:] = False
    return mask


def _build_visual_tokens(
    *,
    full_result: dict,
    qwen_image_tensors: list[torch.Tensor],
    grid_thw_list: list[tuple[int, int, int]],
    vggt_images: torch.Tensor,
    n_images: int,
    merge_size: int,
) -> dict[str, torch.Tensor]:
    """Patchify aligned images and replace processor image-token run lengths."""
    patch_size = 16
    temporal_patch_size = 2
    all_patches = []
    all_grid_thw = []

    for qwen_tensor, (t, grid_h, grid_w) in zip(
        qwen_image_tensors, grid_thw_list
    ):
        channels, _, _ = qwen_tensor.shape
        image_expanded = qwen_tensor.unsqueeze(0).expand(
            temporal_patch_size, -1, -1, -1
        )
        merged_h = grid_h // merge_size
        merged_w = grid_w // merge_size
        patches = image_expanded.reshape(
            1,
            temporal_patch_size,
            channels,
            merged_h,
            merge_size,
            patch_size,
            merged_w,
            merge_size,
            patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        patches = patches.reshape(
            -1, temporal_patch_size * channels * patch_size * patch_size
        )
        all_patches.append(patches)
        all_grid_thw.append(
            torch.tensor([[t, grid_h, grid_w]], dtype=torch.long)
        )

    input_ids = full_result["input_ids"]
    if isinstance(input_ids, list):
        input_ids = torch.tensor(input_ids).unsqueeze(0)
    tokens_per_image = [
        int(t * (grid_h // merge_size) * (grid_w // merge_size))
        for t, grid_h, grid_w in grid_thw_list
    ]
    ids_list = input_ids[0].tolist()
    rewritten_ids = []
    image_index = 0
    position = 0
    while position < len(ids_list):
        if ids_list[position] != IMAGE_TOKEN_INDEX:
            rewritten_ids.append(ids_list[position])
            position += 1
            continue

        run_end = position
        while (
            run_end < len(ids_list)
            and ids_list[run_end] == IMAGE_TOKEN_INDEX
        ):
            run_end += 1
        if image_index >= len(tokens_per_image):
            raise ValueError(
                "Processor emitted more image-token runs than supplied images"
            )
        rewritten_ids.extend(
            [IMAGE_TOKEN_INDEX] * tokens_per_image[image_index]
        )
        image_index += 1
        position = run_end

    if image_index != len(tokens_per_image):
        raise ValueError(
            "Processor emitted fewer image-token runs than supplied images: "
            f"{image_index} runs for {len(tokens_per_image)} images"
        )

    return {
        "input_ids": torch.tensor([rewritten_ids], dtype=torch.long),
        "pixel_values": torch.cat(all_patches, dim=0),
        "image_grid_thw": torch.cat(all_grid_thw, dim=0),
        "vggt_images": vggt_images,
        "vggt_grid_hw": torch.tensor(
            [(grid_h, grid_w) for _, grid_h, grid_w in grid_thw_list],
            dtype=torch.long,
        ),
        "vggt_n_image_frames": torch.tensor([n_images], dtype=torch.long),
    }
