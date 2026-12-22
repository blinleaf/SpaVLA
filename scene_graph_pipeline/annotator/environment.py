"""Dataset and service paths for scene graph construction."""

import os


def graph_path(name: str, default: str | None = None) -> str | None:
    """Read the SpaVLA setting, accepting the original prefix as a fallback."""
    return os.getenv(f"SPAVLA_{name}", os.getenv(f"SIAVLA_{name}", default))


DATA_PATHS = (
    "DATA_ROOT", "OUTPUT_ROOT", "OBJECT_LIST_PATH",
    "BRIDGE_DATASET", "FRACTAL_DATASET", "DROID_DATASET",
    "DROID_DEPTH_ROOT", "DROID_CANDIDATE_MANIFEST", "DROID_ROBOINTER_INDEX",
    "ROBOINTER_LMDB", "ROBOINTER_SEGMENTATION_MAPPING", "ROBOINTER_SEGMENTATION_ROOT",
)
