"""Construct the networks before restoring a full SpaVLA state dictionary."""

from pathlib import Path

from transformers import GenerationConfig
from transformers.initialization import no_init_weights


def build_policy_vlm(model_class, directory, dtype, attn_implementation):
    """Create the VLM and geometry encoder without fetching any backbone weights."""
    root = Path(directory)
    config = model_class.config_class.from_pretrained(root, local_files_only=True)
    with no_init_weights():
        model = model_class._from_config(
            config, dtype=dtype, attn_implementation=attn_implementation
        )
        model.model.visual.vggt_encoder.load_model(str(root / "vggt_config.json"))
    model.generation_config = GenerationConfig.from_pretrained(root, local_files_only=True)
    return model
