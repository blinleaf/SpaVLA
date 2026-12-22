"""Shared calibration quality contract used by every pipeline entry point."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional


class CalibrationQuality(str, Enum):
    """Reliability level for metric 3D consumers."""

    OK = "ok"
    WEAK = "weak"
    INVALID = "invalid"


def _json_float(value: float) -> Optional[float]:
    value = float(value)
    return value if math.isfinite(value) else None


@dataclass
class CalibrationQualityReport:
    """Serializable quality diagnostics for one calibration result.

    ``n_valid_frames`` counts unique frames after tracking/motion gates.
    ``n_anchor_observations`` counts visible ``(frame, anchor)`` pairs.
    ``n_robust_inliers`` counts fitted observations whose final reprojection
    error is within ``robust_inlier_threshold_px``.  Keeping these values
    separate avoids treating two anchors in one frame as two frames.
    """

    status: CalibrationQuality
    reasons: List[str] = field(default_factory=list)
    reprojection_source: str = "fit"
    reproj_median_px: float = float("nan")
    reproj_95p_px: float = float("nan")
    fit_reproj_median_px: float = float("nan")
    fit_reproj_95p_px: float = float("nan")
    holdout_reproj_median_px: float = float("nan")
    holdout_reproj_95p_px: float = float("nan")
    holdout_robust_reproj_95p_px: float = float("nan")
    holdout_inlier_fraction: float = 0.0
    n_holdout_inlier_frames: int = 0
    n_total_frames: int = 0
    n_valid_frames: int = 0
    n_fit_frames: int = 0
    n_holdout_frames: int = 0
    n_anchor_observations: int = 0
    n_fit_observations: int = 0
    n_robust_inliers: int = 0
    robust_inlier_threshold_px: float = float("nan")
    frame_coverage_ratio: float = 0.0
    temporal_span_ratio: float = 0.0
    dual_anchor_coverage_ratio: float = 0.0
    translation_span_m: float = 0.0
    rotation_span_deg: float = 0.0
    depth_scale: float = 1.0
    time_offset_s: float = 0.0
    optimization_success: bool = False

    @property
    def trusted(self) -> bool:
        return self.status == CalibrationQuality.OK

    @property
    def publishable(self) -> bool:
        """Whether this fit may back a metric annotation.

        ``weak`` is intentionally distinct from ``invalid``: it is admitted
        only with at least six temporally cross-validated observations, three
        robust fit inliers, finite reprojection, and a converged optimizer.
        """
        return bool(
            self.status in (CalibrationQuality.OK, CalibrationQuality.WEAK)
            and self.n_valid_frames >= 6
            and self.n_robust_inliers >= 3
            and math.isfinite(self.reproj_median_px)
            and math.isfinite(self.reproj_95p_px)
            and self.optimization_success
        )

    @property
    def approximate(self) -> bool:
        return not self.trusted

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "trusted": self.trusted,
            "publishable": self.publishable,
            "approximate": self.approximate,
            "reasons": list(self.reasons),
            "reprojection_source": self.reprojection_source,
            "reproj_median_px": _json_float(self.reproj_median_px),
            "reproj_95p_px": _json_float(self.reproj_95p_px),
            "fit_reproj_median_px": _json_float(self.fit_reproj_median_px),
            "fit_reproj_95p_px": _json_float(self.fit_reproj_95p_px),
            "holdout_reproj_median_px": _json_float(self.holdout_reproj_median_px),
            "holdout_reproj_95p_px": _json_float(self.holdout_reproj_95p_px),
            "holdout_robust_reproj_95p_px": _json_float(
                self.holdout_robust_reproj_95p_px,
            ),
            "holdout_inlier_fraction": _json_float(
                self.holdout_inlier_fraction,
            ),
            "n_holdout_inlier_frames": int(self.n_holdout_inlier_frames),
            "n_total_frames": int(self.n_total_frames),
            "n_valid_frames": int(self.n_valid_frames),
            "n_fit_frames": int(self.n_fit_frames),
            "n_holdout_frames": int(self.n_holdout_frames),
            "n_anchor_observations": int(self.n_anchor_observations),
            "n_fit_observations": int(self.n_fit_observations),
            "n_robust_inliers": int(self.n_robust_inliers),
            "robust_inlier_threshold_px": _json_float(
                self.robust_inlier_threshold_px,
            ),
            "frame_coverage_ratio": _json_float(self.frame_coverage_ratio),
            "temporal_span_ratio": _json_float(self.temporal_span_ratio),
            "dual_anchor_coverage_ratio": _json_float(self.dual_anchor_coverage_ratio),
            "translation_span_m": _json_float(self.translation_span_m),
            "rotation_span_deg": _json_float(self.rotation_span_deg),
            "depth_scale": _json_float(self.depth_scale),
            "time_offset_s": _json_float(self.time_offset_s),
            "optimization_success": bool(self.optimization_success),
        }


def evaluate_calibration_quality(
    *,
    config: Any,
    fit_reproj_median_px: float,
    fit_reproj_95p_px: float,
    holdout_reproj_median_px: float,
    holdout_reproj_95p_px: float,
    holdout_robust_reproj_95p_px: float = float("nan"),
    holdout_inlier_fraction: float = 0.0,
    n_holdout_inlier_frames: int = 0,
    n_total_frames: int,
    n_valid_frames: int,
    n_fit_frames: int,
    n_holdout_frames: int,
    n_anchor_observations: int,
    n_fit_observations: int,
    n_robust_inliers: int,
    frame_coverage_ratio: float,
    temporal_span_ratio: float,
    dual_anchor_coverage_ratio: float,
    translation_span_m: float,
    rotation_span_deg: float,
    depth_scale: float,
    time_offset_s: float,
    optimization_success: bool,
    robust_inlier_threshold_px: float = float("nan"),
) -> CalibrationQualityReport:
    """Apply the single shared quality policy.

    Held-out reprojection is preferred whenever a holdout set exists.  The
    looser thresholds distinguish a usable-but-approximate result from a hard
    failure; downstream code decides how to render the approximate result.
    """

    min_frames = int(getattr(config, "calibration_min_valid_frames", 10))
    min_robust = int(getattr(config, "quality_min_robust_inliers", 3))
    ok_min_robust = int(getattr(
        config, "quality_ok_min_robust_inliers", 4,
    ))
    ok_med = float(getattr(config, "quality_ok_reproj_median_px", 12.0))
    ok_95p = float(getattr(config, "quality_ok_reproj_95p_px", 25.0))
    weak_med = float(getattr(config, "quality_weak_reproj_median_px", 20.0))
    weak_95p = float(getattr(config, "quality_weak_reproj_95p_px", 40.0))
    holdout_min_inlier_fraction = float(getattr(
        config, "quality_holdout_min_inlier_fraction", 0.75,
    ))
    scale_min = float(getattr(config, "quality_depth_scale_min", 0.5))
    scale_max = float(getattr(config, "quality_depth_scale_max", 2.0))
    min_coverage = float(getattr(config, "quality_min_frame_coverage", 0.30))
    min_temporal_span = float(getattr(config, "quality_min_temporal_span", 0.50))
    min_translation = float(getattr(config, "quality_min_translation_span_m", 0.015))

    use_holdout = n_holdout_frames > 0
    use_robust_holdout = bool(
        use_holdout
        and n_holdout_frames >= 4
        and n_holdout_inlier_frames >= 3
        and holdout_inlier_fraction >= holdout_min_inlier_fraction
        and math.isfinite(holdout_robust_reproj_95p_px)
        and holdout_robust_reproj_95p_px <= weak_95p
        and holdout_reproj_95p_px > weak_95p
    )
    reproj_median = (
        holdout_reproj_median_px if use_holdout else fit_reproj_median_px
    )
    reproj_95p = (
        holdout_robust_reproj_95p_px
        if use_robust_holdout
        else holdout_reproj_95p_px if use_holdout else fit_reproj_95p_px
    )
    borderline_holdout_supported = bool(
        use_holdout
        and n_holdout_frames >= 3
        and n_holdout_inlier_frames == n_holdout_frames
        and holdout_inlier_fraction >= 0.99
        and n_robust_inliers >= min_robust
        and frame_coverage_ratio >= min_coverage
        and temporal_span_ratio >= min_temporal_span
        and math.isfinite(fit_reproj_median_px)
        and fit_reproj_median_px <= ok_med
        and math.isfinite(fit_reproj_95p_px)
        and fit_reproj_95p_px <= ok_95p
        and math.isfinite(reproj_median)
        and reproj_median <= 1.10 * weak_med
        and math.isfinite(reproj_95p)
        and reproj_95p <= weak_95p
    )

    hard_reasons: List[str] = []
    weak_reasons: List[str] = []
    if use_robust_holdout:
        weak_reasons.append(
            "holdout_outliers_trimmed:"
            f"{n_holdout_frames - n_holdout_inlier_frames}/{n_holdout_frames}"
        )

    publishable_min_frames = int(getattr(
        config, "calibration_publishable_min_frames", 6,
    ))
    if n_valid_frames < publishable_min_frames:
        hard_reasons.append(
            f"too_few_valid_frames:{n_valid_frames}<{publishable_min_frames}"
        )
    elif n_valid_frames < min_frames:
        if n_holdout_frames <= 0:
            hard_reasons.append(
                "small_sample_without_temporal_holdout:"
                f"{n_valid_frames}<{min_frames}"
            )
        else:
            weak_reasons.append(
                f"small_cross_validated_sample:{n_valid_frames}<{min_frames}"
            )
    if n_robust_inliers == 0:
        hard_reasons.append("no_robust_inliers")
    elif n_robust_inliers < min_robust:
        hard_reasons.append(
            f"too_few_robust_inliers:{n_robust_inliers}<{min_robust}"
        )
    elif n_robust_inliers < ok_min_robust:
        weak_reasons.append(
            f"limited_robust_inliers:{n_robust_inliers}<{ok_min_robust}"
        )
    if not math.isfinite(reproj_median):
        hard_reasons.append("reproj_median_non_finite")
    elif reproj_median > weak_med and borderline_holdout_supported:
        weak_reasons.append(
            "borderline_holdout_supported_by_strong_fit:"
            f"{reproj_median:.2f}>{weak_med:g}"
        )
    elif reproj_median > weak_med:
        hard_reasons.append(f"reproj_median_high:{reproj_median:.2f}>{weak_med:g}")
    elif reproj_median > ok_med:
        weak_reasons.append(f"reproj_median_weak:{reproj_median:.2f}>{ok_med:g}")
    if not math.isfinite(reproj_95p):
        hard_reasons.append("reproj_95p_non_finite")
    elif reproj_95p > weak_95p:
        hard_reasons.append(f"reproj_95p_high:{reproj_95p:.2f}>{weak_95p:g}")
    elif reproj_95p > ok_95p:
        weak_reasons.append(f"reproj_95p_weak:{reproj_95p:.2f}>{ok_95p:g}")
    if not math.isfinite(depth_scale) or not scale_min <= depth_scale <= scale_max:
        hard_reasons.append(
            f"depth_scale_out_of_range:{depth_scale:.3f} not in [{scale_min:g},{scale_max:g}]"
        )
    if frame_coverage_ratio < min_coverage:
        weak_reasons.append(
            f"low_frame_coverage:{frame_coverage_ratio:.2f}<{min_coverage:g}"
        )
    if temporal_span_ratio < min_temporal_span:
        weak_reasons.append(
            f"low_temporal_span:{temporal_span_ratio:.2f}<{min_temporal_span:g}"
        )
    if translation_span_m < min_translation:
        weak_reasons.append(
            f"low_translation_span:{translation_span_m:.4f}<{min_translation:g}m"
        )
    if not optimization_success:
        hard_reasons.append("optimization_not_converged")

    if hard_reasons:
        status = CalibrationQuality.INVALID
    elif weak_reasons:
        status = CalibrationQuality.WEAK
    else:
        status = CalibrationQuality.OK

    return CalibrationQualityReport(
        status=status,
        reasons=hard_reasons + weak_reasons,
        reprojection_source=(
            "holdout_robust_majority"
            if use_robust_holdout else "holdout" if use_holdout else "fit"
        ),
        reproj_median_px=float(reproj_median),
        reproj_95p_px=float(reproj_95p),
        fit_reproj_median_px=float(fit_reproj_median_px),
        fit_reproj_95p_px=float(fit_reproj_95p_px),
        holdout_reproj_median_px=float(holdout_reproj_median_px),
        holdout_reproj_95p_px=float(holdout_reproj_95p_px),
        holdout_robust_reproj_95p_px=float(
            holdout_robust_reproj_95p_px,
        ),
        holdout_inlier_fraction=float(holdout_inlier_fraction),
        n_holdout_inlier_frames=int(n_holdout_inlier_frames),
        n_total_frames=int(n_total_frames),
        n_valid_frames=int(n_valid_frames),
        n_fit_frames=int(n_fit_frames),
        n_holdout_frames=int(n_holdout_frames),
        n_anchor_observations=int(n_anchor_observations),
        n_fit_observations=int(n_fit_observations),
        n_robust_inliers=int(n_robust_inliers),
        robust_inlier_threshold_px=float(robust_inlier_threshold_px),
        frame_coverage_ratio=float(frame_coverage_ratio),
        temporal_span_ratio=float(temporal_span_ratio),
        dual_anchor_coverage_ratio=float(dual_anchor_coverage_ratio),
        translation_span_m=float(translation_span_m),
        rotation_span_deg=float(rotation_span_deg),
        depth_scale=float(depth_scale),
        time_offset_s=float(time_offset_s),
        optimization_success=bool(optimization_success),
    )
