"""
Unified geometry result container for multi-view geometry providers.

Supported providers: DA3, VGGT, Pi3
All providers return GeometryResult with a common interface.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class GeometryResult:
    """Standardized geometry output from any provider."""
    depths: List[np.ndarray]  # (N, H, W)
    intrinsics: List[np.ndarray]  # (N, 3, 3)
    extrinsics: List[np.ndarray]  # (N, 4, 4) cam2world
    point_maps: List[np.ndarray] = field(default_factory=list)  # (N, H, W, 3) optional
    confidences: Optional[List[np.ndarray]] = None  # (N, H, W)
    source: str = "unknown"  # "vggt" / "pi3" / "da3"
