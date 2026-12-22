"""Reference single-frame inference: generate answer, rebuild QA KV, act.

Returns normalized actions. The caller must use the training dataset's own
unnormalizer and embodiment conventions. No checkpoint/server defaults change.
This deliberately recomputes VLM KV after generation; KV handoff is not implied.
"""

from __future__ import annotations

import torch

from qwenvl.data.data_processor import DataCollatorForSupervisedDataset
from qwenvl.data.lerobot.action_inputs import (
    CHAT_END_TOKEN_ID, build_action_model_inputs, build_reasoning_generation_inputs,
    build_spatial_action_turns,
)


VLM_INPUT_KEYS = {"input_ids", "attention_mask", "position_ids", "pixel_values",
             "image_grid_thw", "vggt_images", "vggt_grid_hw", "vggt_n_image_frames"}


@torch.no_grad()
def generate_answer_then_action(*, flow_model, processor, image, question,
                                robot_state, action_instruction=None,
                                max_new_tokens=256, num_inference_steps=None,
                                dtype=torch.bfloat16):
    """2.1: question only. 2.2: question, then original action_instruction.

    There is deliberately no ground-truth answer argument. ``robot_state`` must
    already match training (including all zeros if training omitted state).
    ``num_inference_steps`` counts flow integration steps, not horizon H.
    """
    if flow_model.training:
        raise ValueError("Call flow_model.eval() before answer/action inference")
    if max_new_tokens < 1 or robot_state.ndim != 2 or robot_state.shape[0] != 1:
        raise ValueError("Reference inference requires one sample and positive max_new_tokens")
    device = robot_state.device
    collator = DataCollatorForSupervisedDataset(processor.tokenizer)

    def to_vlm(sample):
        if sample["input_ids"].shape[1] > processor.tokenizer.model_max_length:
            raise ValueError("Answer/action context exceeds model_max_length; refusing truncation")
        batch = collator([sample])
        return {key: (value.to(device=device, dtype=dtype) if value.is_floating_point()
                      else value.to(device=device))
                for key, value in batch.items() if key in VLM_INPUT_KEYS and value is not None}

    prefix = build_reasoning_generation_inputs(
        images=[image], prompt=question, processor=processor,
        conversation_turns=[{"role": "user", "text": question, "image_indices": [0]}])
    vlm_inputs = to_vlm(prefix)
    prefix_length = vlm_inputs["input_ids"].shape[1]
    generated = flow_model.vlm.generate(
        **vlm_inputs, do_sample=False, max_new_tokens=int(max_new_tokens),
        use_cache=True, eos_token_id=CHAT_END_TOKEN_ID,
        return_dict_in_generate=False,
    )
    if (not torch.is_tensor(generated) or generated.ndim != 2
            or generated.shape[0] != 1 or generated.shape[1] <= prefix_length):
        raise RuntimeError("Answer generation did not return a single completed sequence")
    if not torch.equal(generated[:, :prefix_length], vlm_inputs["input_ids"]):
        raise RuntimeError("Generated sequence does not retain the supplied QA prefix")
    answer_ids = generated[0, prefix_length:]
    if answer_ids[-1].item() != CHAT_END_TOKEN_ID:
        raise RuntimeError("Answer did not reach <|im_end|>; action head was not run")
    answer = processor.tokenizer.decode(answer_ids[:-1].tolist(),
                                        skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
    if not answer.strip():
        raise RuntimeError("Empty answer; action head was not run")
    turns = build_spatial_action_turns(instruction=action_instruction,
                                       question=question, answer=answer)
    full = build_action_model_inputs(images=[image], prompt=question,
                                    processor=processor, conversation_turns=turns)
    # Exact prefix/answer IDs matter, especially whitespace and registered boxes.
    expected = generated[0].cpu()
    if not torch.equal(full["input_ids"][0, :len(expected)].cpu(), expected):
        raise RuntimeError("Answer round-trip changed generated token IDs; action head was not run")
    action_inputs = to_vlm(full)
    normalized_actions = flow_model.sample_actions(
        action_inputs, robot_state.to(dtype=dtype), n_steps=num_inference_steps)
    return {"answer": answer, "normalized_actions": normalized_actions}
