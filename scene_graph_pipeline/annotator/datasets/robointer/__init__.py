"""
RoboInter LMDB dataset reader.

Reads subtask annotations from the RoboInter LMDB database (35GB).
Each entry is keyed by `{id}_{view}` and contains per-frame annotations
with fields: substask, primitive_skill, time_clip, object_box, etc.
"""

from .reader import RoboInterLMDBReader
from .droid_evidence import (
    DROIDRoboInterError,
    DROIDRoboInterIndex,
    RoboInterDROIDEpisodeEvidence,
)
from .segmentation import (
    RoboInterSegmentationError,
    RoboInterSegmentationMask,
    RoboInterSegmentationStore,
)

__all__ = [
    "DROIDRoboInterError",
    "DROIDRoboInterIndex",
    "RoboInterDROIDEpisodeEvidence",
    "RoboInterLMDBReader",
    "RoboInterSegmentationError",
    "RoboInterSegmentationMask",
    "RoboInterSegmentationStore",
]
