"""
Shape Fitters — category-aware shape estimation for 3D metric correction.

Each fitter takes visible 3D points + 2D mask and estimates full object dimensions
by fitting a geometric primitive (cuboid, cylinder, ellipsoid).

Usage:
    result = dispatch_shape_fitter(
        support_type="hollow_container",
        object_name="colander",
        points_3d=pts, mask_2d=mask, intrinsics=K, table_plane=plane
    )
    if result is not None:
        length, width, height = result.length, result.width, result.height
"""

import logging
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple, List

logger = logging.getLogger(__name__)


@dataclass
class ShapeFitResult:
    """Result from a shape fitter."""
    length: float
    width: float
    height: float
    shape_family: str  # "cuboid" / "cylinder" / "ellipsoid"
    fit_iou: float  # silhouette IoU vs original mask
    fit_residual: float  # mean distance from points to fitted surface (meters)
    source: str  # "cuboid_fit" / "cylinder_fit" / "ellipsoid_prior"


class ShapeFitter(ABC):
    """Base class for category-aware shape estimation."""

    @abstractmethod
    def fit(
        self,
        points_3d: np.ndarray,
        mask_2d: np.ndarray,
        intrinsics: np.ndarray,
        table_plane: Optional[Tuple[np.ndarray, float]] = None,
    ) -> Optional[ShapeFitResult]:
        """Fit shape model to points + mask, return corrected dimensions."""
        pass

    @abstractmethod
    def can_handle(self, support_type: str, object_name: str) -> bool:
        """Whether this fitter applies to the given object."""
        pass


class CuboidFitter(ShapeFitter):
    """Fits axis-aligned cuboid to boxes, cartons, blocks."""

    _KEYWORDS = {"box", "block", "cube", "carton", "can", "brick", "crate"}

    def can_handle(self, support_type: str, object_name: str) -> bool:
        if support_type == "freestanding_rigid":
            name_lower = object_name.lower()
            return any(kw in name_lower for kw in self._KEYWORDS)
        return False

    def fit(
        self,
        points_3d: np.ndarray,
        mask_2d: np.ndarray,
        intrinsics: np.ndarray,
        table_plane: Optional[Tuple[np.ndarray, float]] = None,
    ) -> Optional[ShapeFitResult]:
        if len(points_3d) < 50:
            return None

        try:
            from sklearn.decomposition import PCA

            # PCA to find principal axes in XY plane
            pca = PCA(n_components=3)
            pca.fit(points_3d)
            projected = pca.transform(points_3d)

            # Get extents along each PCA axis (5th-95th percentile)
            extents = []
            for axis in range(3):
                lo = np.percentile(projected[:, axis], 5)
                hi = np.percentile(projected[:, axis], 95)
                extents.append(hi - lo)

            # Sort: L >= W >= H for cuboid
            extents_sorted = sorted(extents, reverse=True)
            length, width, height = extents_sorted

            # For cube-like objects, apply soft prior: nudge L/W ratio toward 1.0
            lw_ratio = length / max(width, 0.001)
            if lw_ratio < 1.5:  # roughly cube-like
                avg_lw = (length + width) / 2.0
                length = 0.7 * length + 0.3 * avg_lw
                width = 0.7 * width + 0.3 * avg_lw

            # Use table plane for height if available
            if table_plane is not None:
                normal, d_plane = table_plane
                signed_dist = points_3d @ normal + d_plane
                if np.median(signed_dist) > 0:
                    signed_dist = -signed_dist
                h_lo, h_hi = np.percentile(signed_dist, [5, 95])
                height_from_plane = h_hi - h_lo
                if height_from_plane > 0.005:
                    height = height_from_plane

            # Compute simple fit quality: residual from cuboid surface
            center = points_3d.mean(axis=0)
            half_extents = np.array(extents_sorted) / 2.0
            dists_to_surface = []
            for pt in points_3d[::max(1, len(points_3d) // 200)]:
                local = np.abs(pca.transform((pt - center).reshape(1, -1))[0])
                face_dists = np.abs(local - half_extents)
                dists_to_surface.append(float(np.min(face_dists)))
            fit_residual = float(np.mean(dists_to_surface)) if dists_to_surface else 0.0

            # Approximate silhouette IoU (simplified: use mask area ratio)
            fit_iou = min(1.0, max(0.0, 1.0 - fit_residual / 0.05))

            return ShapeFitResult(
                length=length,
                width=width,
                height=height,
                shape_family="cuboid",
                fit_iou=fit_iou,
                fit_residual=fit_residual,
                source="cuboid_fit",
            )
        except Exception as e:
            logger.warning(f"CuboidFitter failed: {e}")
            return None


class CylinderFitter(ShapeFitter):
    """Fits cylinder to pots, bowls, cups, colanders."""

    _KEYWORDS = {"pot", "bowl", "cup", "colander", "mug", "pan", "saucepan",
                 "bucket", "jar", "vase", "glass", "tumbler"}

    def can_handle(self, support_type: str, object_name: str) -> bool:
        if support_type == "hollow_container":
            return True
        name_lower = object_name.lower()
        return any(kw in name_lower for kw in self._KEYWORDS)

    def fit(
        self,
        points_3d: np.ndarray,
        mask_2d: np.ndarray,
        intrinsics: np.ndarray,
        table_plane: Optional[Tuple[np.ndarray, float]] = None,
    ) -> Optional[ShapeFitResult]:
        if len(points_3d) < 50:
            return None

        try:
            # Project points to XY plane, fit circle to estimate diameter
            xy = points_3d[:, :2]
            center_xy = np.median(xy, axis=0)
            radii = np.sqrt(np.sum((xy - center_xy) ** 2, axis=1))

            # Use 90th percentile radius to handle partial visibility
            radius = float(np.percentile(radii, 90))
            diameter = 2.0 * radius

            # Height from table plane or z-range
            if table_plane is not None:
                normal, d_plane = table_plane
                signed_dist = points_3d @ normal + d_plane
                if np.median(signed_dist) > 0:
                    signed_dist = -signed_dist
                h_lo, h_hi = np.percentile(signed_dist, [5, 95])
                height = h_hi - h_lo
            else:
                z_lo, z_hi = np.percentile(points_3d[:, 2], [5, 95])
                height = z_hi - z_lo

            # For cylindrical objects, L ≈ W ≈ diameter
            length = diameter
            width = diameter

            # Fit residual: distance from each point to cylinder surface
            dists = np.abs(radii - radius)
            fit_residual = float(np.mean(dists))

            # Approximate IoU
            fit_iou = min(1.0, max(0.0, 1.0 - fit_residual / 0.03))

            return ShapeFitResult(
                length=length,
                width=width,
                height=height,
                shape_family="cylinder",
                fit_iou=fit_iou,
                fit_residual=fit_residual,
                source="cylinder_fit",
            )
        except Exception as e:
            logger.warning(f"CylinderFitter failed: {e}")
            return None


class EllipsoidFitter(ShapeFitter):
    """Fits ellipsoid to eggs, fruits, balls."""

    _KEYWORDS = {"egg", "ball", "apple", "orange", "lemon", "tomato",
                 "sphere", "lime", "peach", "plum", "grape"}

    def can_handle(self, support_type: str, object_name: str) -> bool:
        name_lower = object_name.lower()
        return any(kw in name_lower for kw in self._KEYWORDS)

    def fit(
        self,
        points_3d: np.ndarray,
        mask_2d: np.ndarray,
        intrinsics: np.ndarray,
        table_plane: Optional[Tuple[np.ndarray, float]] = None,
    ) -> Optional[ShapeFitResult]:
        if len(points_3d) < 30:
            return None

        try:
            from sklearn.decomposition import PCA

            # PCA to find semi-axes
            pca = PCA(n_components=3)
            pca.fit(points_3d)
            projected = pca.transform(points_3d)

            # Visible extents along PCA axes
            semi_axes = []
            for axis in range(3):
                lo = np.percentile(projected[:, axis], 5)
                hi = np.percentile(projected[:, axis], 95)
                semi_axes.append((hi - lo) / 2.0)

            semi_axes_sorted = sorted(semi_axes, reverse=True)

            # For ellipsoid, assume backside symmetry:
            # H = 2 * visible z_max from contact point
            if table_plane is not None:
                normal, d_plane = table_plane
                signed_dist = points_3d @ normal + d_plane
                if np.median(signed_dist) > 0:
                    signed_dist = -signed_dist
                h_max = float(np.percentile(signed_dist, 95))
                # Height = 2 * distance from contact to apex (symmetric)
                height = max(2.0 * h_max, 2.0 * semi_axes_sorted[2])
            else:
                height = 2.0 * semi_axes_sorted[2]

            length = 2.0 * semi_axes_sorted[0]
            width = 2.0 * semi_axes_sorted[1]

            # Fit residual: distance from points to ellipsoid surface
            center = points_3d.mean(axis=0)
            normalized = (projected - pca.transform(center.reshape(1, -1))) / np.array(
                [max(s, 0.001) for s in semi_axes]
            )
            radial_dist = np.sqrt(np.sum(normalized ** 2, axis=1))
            fit_residual = float(np.mean(np.abs(radial_dist - 1.0)))

            fit_iou = min(1.0, max(0.0, 1.0 - fit_residual / 0.5))

            return ShapeFitResult(
                length=length,
                width=width,
                height=height,
                shape_family="ellipsoid",
                fit_iou=fit_iou,
                fit_residual=fit_residual,
                source="ellipsoid_prior",
            )
        except Exception as e:
            logger.warning(f"EllipsoidFitter failed: {e}")
            return None


def dispatch_shape_fitter(
    support_type: str,
    object_name: str,
    points_3d: np.ndarray,
    mask_2d: np.ndarray,
    intrinsics: np.ndarray,
    table_plane: Optional[Tuple[np.ndarray, float]] = None,
) -> Optional[ShapeFitResult]:
    """
    Dispatch appropriate shape fitter based on object type and name.

    Returns ShapeFitResult if a fitter succeeds with IoU > 0.3, else None
    (caller should fall back to generic PCA).
    """
    fitters: List[ShapeFitter] = [CuboidFitter(), CylinderFitter(), EllipsoidFitter()]
    for fitter in fitters:
        if fitter.can_handle(support_type, object_name):
            result = fitter.fit(points_3d, mask_2d, intrinsics, table_plane)
            if result is not None and result.fit_iou > 0.3:
                logger.info(
                    f"  Shape fitter ({result.source}): "
                    f"L={result.length*100:.1f}cm W={result.width*100:.1f}cm "
                    f"H={result.height*100:.1f}cm IoU={result.fit_iou:.2f}"
                )
                return result
    return None
