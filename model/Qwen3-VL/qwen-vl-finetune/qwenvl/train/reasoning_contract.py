"""Cross-check dataset routes against the model/training configuration."""

from __future__ import annotations


def validate_reasoning_training_contract(
    *,
    train_dataset,
    flow_model,
    model_args,
    data_args,
) -> set[str]:
    """Fail before Trainer startup if reasoning supervision would be ignored."""
    supervision_modes: set[str] = set()

    def visit(dataset):
        for summary in getattr(dataset, "annotation_summaries", []):
            supervision_modes.update(summary.get("possible_supervision_modes", []))
            mode_counts = summary.get("kept_supervision_mode_counts", {})
            supervision_modes.update(
                mode for mode, count in mode_counts.items() if int(count) > 0
            )
        for child in getattr(dataset, "datasets", []):
            visit(child)

    visit(train_dataset)
    reasoning_modes = supervision_modes.intersection(
        {"reasoning_only", "reasoning_action", "inverse_dynamics_joint", "qa_then_action"}
    )
    if not reasoning_modes:
        return supervision_modes
    if flow_model is None:
        raise ValueError(
            "Reasoning/action supervision requires tune_action_expert=True so "
            "both routes share the audited FlowMatchingWithExpert forward"
        )
    lm_weight = float(getattr(flow_model.action_config, "lm_loss_weight", 0.0))
    if lm_weight <= 0:
        raise ValueError(
            "Reasoning samples are present but lm_loss_weight is not positive"
        )
    if not bool(getattr(model_args, "tune_mm_llm", False)):
        raise ValueError(
            "Reasoning samples require tune_mm_llm=True; otherwise their text "
            "loss cannot train the language model"
        )
    if not any(parameter.requires_grad for parameter in flow_model.vlm.parameters()):
        raise ValueError("Reasoning samples are present but the entire VLM is frozen")
    if bool(getattr(data_args, "data_flatten", False)) or bool(
        getattr(data_args, "data_packing", False)
    ):
        raise ValueError(
            "Per-sample action/reasoning routes require padded batches; disable "
            "data_flatten and data_packing"
        )
    max_images = int(getattr(data_args, "max_images", 0) or 0)
    multi_image_reasoning_modes = reasoning_modes.intersection(
        {"reasoning_only", "inverse_dynamics_joint"}
    )
    if multi_image_reasoning_modes and 0 < max_images < 2:
        raise ValueError(
            "Bridge type-2/3 reasoning uses current+future images; max_images "
            "must be 0 or at least 2"
        )
    if (
        multi_image_reasoning_modes
        and bool(getattr(model_args, "vggt_require_single_frame_scenes", False))
    ):
        raise ValueError(
            "Future-frame reasoning scenes contain two images; disable "
            "vggt_require_single_frame_scenes so VGGT preserves each scene's "
            "multi-frame boundary"
        )
    return supervision_modes
