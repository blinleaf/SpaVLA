"""Conservative metric-depth scale calibration from gripper evidence.

The estimator intentionally leaves depth untouched unless two independent
signals agree: metric EEF trajectory displacement and WidowX CAD dimensions.
All computations use per-frame native DA3 depth; no seed frame is reused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from annotator.configs.pipeline_config import CalibrationParams
from annotator.pipeline.metric_3d.gripper_calibrator import GripperScaleCalibrator
from annotator.pipeline.metric_3d.robot_cad import robot_cad_provenance


def _finite_float(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _json_safe(value: Any) -> Any:
    """Recursively remove NumPy scalars and non-finite JSON numbers."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    return value


@dataclass
class ScaleEvidence:
    """One independently fitted multiplicative scale."""

    name: str
    scale: Optional[float] = None
    n_samples: int = 0
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    dispersion: float = float("inf")
    valid: bool = False
    reason: Optional[str] = None
    inlier_values: List[float] = field(default_factory=list, repr=False)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "scale": _finite_float(self.scale),
            "n_samples": int(self.n_samples),
            "n_inliers": int(self.n_inliers),
            "inlier_ratio": _finite_float(self.inlier_ratio),
            "dispersion": _finite_float(self.dispersion),
            "valid": bool(self.valid),
            "reason": self.reason,
            "diagnostics": _json_safe(self.diagnostics),
        }


@dataclass
class MetricCalibrationResult:
    """Serializable decision for one episode."""

    status: str
    applied_scale: float = 1.0
    applied_bias_m: float = 0.0
    metric_verified: bool = False
    model_type: str = "native"
    intrinsics_source: Optional[str] = None
    trajectory: ScaleEvidence = field(
        default_factory=lambda: ScaleEvidence("trajectory")
    )
    pose_depth: ScaleEvidence = field(
        default_factory=lambda: ScaleEvidence("pose_depth")
    )
    gripper_size: ScaleEvidence = field(
        default_factory=lambda: ScaleEvidence("gripper_size")
    )
    valid_frames: int = 0
    evidence_agreement: Optional[float] = None
    confidence: float = 0.0
    scale_source: Optional[str] = None
    rejection_reason: Optional[str] = None
    validation_3d_p95_m: Optional[float] = None
    validation_3d_raw_p95_m: Optional[float] = None
    validation_3d_median_m: Optional[float] = None
    validation_frames: int = 0
    validation_inlier_frames: int = 0
    validation_outlier_frames: int = 0
    validation_inlier_fraction: Optional[float] = None
    validation_method: Optional[str] = None
    validation_block_count: int = 0
    validation_passing_blocks: int = 0
    validation_block_fraction: Optional[float] = None
    validation_block_medians_m: List[float] = field(default_factory=list)
    validation_frame_errors_m: List[Dict[str, Any]] = field(default_factory=list)
    cross_validated_weak: bool = False
    rejection_stage: Optional[str] = None
    model_diagnostics: Dict[str, Any] = field(default_factory=dict)
    robot_cad: Dict[str, Any] = field(default_factory=dict)
    version: str = "robot_cad_consensus_v8"

    @property
    def correction_applied(self) -> bool:
        return bool(
            self.metric_verified
            and self.status == "applied"
            and (
                abs(float(self.applied_scale) - 1.0) > 1e-9
                or abs(float(self.applied_bias_m)) > 1e-9
            )
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "status": self.status,
            "applied_scale": float(self.applied_scale),
            "applied_bias_m": float(self.applied_bias_m),
            "metric_verified": bool(self.metric_verified),
            "model_type": self.model_type,
            "intrinsics_source": self.intrinsics_source,
            "trajectory_scale": _finite_float(self.trajectory.scale),
            "pose_depth_scale": _finite_float(self.pose_depth.scale),
            "gripper_size_scale": _finite_float(self.gripper_size.scale),
            "trajectory": self.trajectory.to_dict(),
            "pose_depth": self.pose_depth.to_dict(),
            "gripper_size": self.gripper_size.to_dict(),
            "valid_frames": int(self.valid_frames),
            "evidence_agreement": _finite_float(self.evidence_agreement),
            "confidence": float(self.confidence),
            "scale_source": self.scale_source,
            "rejection_reason": self.rejection_reason,
            "validation_3d_p95_m": _finite_float(
                self.validation_3d_p95_m
            ),
            "validation_3d_raw_p95_m": _finite_float(
                self.validation_3d_raw_p95_m
            ),
            "validation_3d_median_m": _finite_float(
                self.validation_3d_median_m
            ),
            "validation_frames": int(self.validation_frames),
            "validation_inlier_frames": int(
                self.validation_inlier_frames
            ),
            "validation_outlier_frames": int(
                self.validation_outlier_frames
            ),
            "validation_inlier_fraction": _finite_float(
                self.validation_inlier_fraction
            ),
            "validation_method": self.validation_method,
            "validation_block_count": int(self.validation_block_count),
            "validation_passing_blocks": int(
                self.validation_passing_blocks
            ),
            "validation_block_fraction": _finite_float(
                self.validation_block_fraction
            ),
            "validation_block_medians_m": [
                float(value) for value in self.validation_block_medians_m
            ],
            "validation_frame_errors_m": _json_safe(
                self.validation_frame_errors_m
            ),
            "cross_validated_weak": bool(self.cross_validated_weak),
            "rejection_stage": self.rejection_stage,
            "model_diagnostics": _json_safe(self.model_diagnostics),
            "robot_cad": _json_safe(self.robot_cad),
        }


class GripperConsensusCalibrator:
    """Fit a safe episode scale from trajectory and physical-size evidence."""

    def __init__(
        self,
        config: CalibrationParams,
        dataset_name: Optional[str],
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config
        self.dataset_name = dataset_name
        self.logger = logger or logging.getLogger(__name__)
        self.size_calibrator = GripperScaleCalibrator(
            dataset_name=dataset_name,
            logger=self.logger,
            scale_min=float(config.metric_scale_min),
            scale_max=float(config.metric_scale_max),
        )

    @staticmethod
    def _primary_points(points_2d: np.ndarray) -> np.ndarray:
        points = np.asarray(points_2d, dtype=np.float64)
        return points[:, 0, :] if points.ndim == 3 else points

    @staticmethod
    def _primary_visibility(visibility: np.ndarray) -> np.ndarray:
        visible = np.asarray(visibility, dtype=bool)
        return visible[:, 0] if visible.ndim == 2 else visible

    @staticmethod
    def _resize_mask(mask: Optional[np.ndarray], shape: Tuple[int, int]) -> Optional[np.ndarray]:
        if mask is None:
            return None
        mask = np.asarray(mask, dtype=np.uint8)
        if mask.shape[:2] != shape:
            mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        return mask.astype(bool)

    @staticmethod
    def _scale_intrinsics(
        intrinsics: np.ndarray,
        image_shape: Tuple[int, int],
        depth_shape: Tuple[int, int],
    ) -> np.ndarray:
        image_h, image_w = image_shape
        depth_h, depth_w = depth_shape
        result = np.asarray(intrinsics, dtype=np.float64).copy()
        result[0, :] *= depth_w / max(float(image_w), 1.0)
        result[1, :] *= depth_h / max(float(image_h), 1.0)
        result[2, :] = [0.0, 0.0, 1.0]
        return result

    def _confidence_filter(
        self,
        candidate: np.ndarray,
        confidence: Optional[np.ndarray],
    ) -> np.ndarray:
        if confidence is None or not candidate.any():
            return candidate
        conf = np.asarray(confidence, dtype=np.float64)
        if conf.shape != candidate.shape:
            conf = cv2.resize(
                conf.astype(np.float32),
                (candidate.shape[1], candidate.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        values = conf[candidate]
        values = values[np.isfinite(values)]
        if len(values) < 8:
            return candidate
        keep_fraction = float(self.config.metric_confidence_keep_fraction)
        threshold = float(np.quantile(values, max(0.0, 1.0 - keep_fraction)))
        return candidate & np.isfinite(conf) & (conf >= threshold)

    def _anchor_sample(
        self,
        depth: np.ndarray,
        confidence: Optional[np.ndarray],
        mask: Optional[np.ndarray],
        uv: np.ndarray,
        intrinsics: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, float, np.ndarray]]:
        depth = np.asarray(depth, dtype=np.float64)
        h, w = depth.shape
        u = int(np.clip(round(float(uv[0])), 0, w - 1))
        v = int(np.clip(round(float(uv[1])), 0, h - 1))
        radius = max(5, int(round(min(h, w) * 0.018)))
        local = np.zeros((h, w), dtype=bool)
        local[max(0, v - radius):min(h, v + radius + 1),
              max(0, u - radius):min(w, u + radius + 1)] = True
        resized_mask = self._resize_mask(mask, (h, w))
        if resized_mask is not None and resized_mask.any():
            kernel_size = max(1, int(self.config.metric_mask_erode_px))
            kernel = np.ones((2 * kernel_size + 1, 2 * kernel_size + 1), np.uint8)
            eroded = cv2.erode(resized_mask.astype(np.uint8), kernel, iterations=1).astype(bool)
            masked_local = local & eroded
            if masked_local.sum() >= 5:
                local = masked_local
        candidate = local & np.isfinite(depth) & (depth > 0.01) & (depth < 10.0)
        candidate = self._confidence_filter(candidate, confidence)
        values = depth[candidate]
        if len(values) < 5:
            return None
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        tolerance = max(0.01, 3.0 * 1.4826 * mad)
        keep = candidate & (np.abs(depth - median) <= tolerance)
        values = depth[keep]
        if len(values) < 3:
            return None
        z = float(np.median(values))
        fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
        cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
        point = np.array([(uv[0] - cx) * z / fx, (uv[1] - cy) * z / fy, z])
        return point, z, keep

    @staticmethod
    def _robust_evidence(
        name: str,
        values: Sequence[float],
        *,
        min_samples: int,
        min_inlier_ratio: float,
        max_dispersion: float,
    ) -> ScaleEvidence:
        array = np.asarray(values, dtype=np.float64)
        array = array[np.isfinite(array) & (array > 0.0)]
        evidence = ScaleEvidence(name=name, n_samples=int(len(array)))
        if len(array):
            evidence.diagnostics["sample_p10"] = float(
                np.quantile(array, 0.10)
            )
            evidence.diagnostics["sample_p50"] = float(np.median(array))
            evidence.diagnostics["sample_p90"] = float(
                np.quantile(array, 0.90)
            )
        if len(array) < min_samples:
            evidence.reason = f"too_few_samples:{len(array)}<{min_samples}"
            return evidence
        median = float(np.median(array))
        mad = float(np.median(np.abs(array - median)))
        tolerance = max(0.05 * median, 3.0 * 1.4826 * mad)
        inliers = array[np.abs(array - median) <= tolerance]
        evidence.n_inliers = int(len(inliers))
        evidence.inlier_ratio = float(len(inliers) / max(len(array), 1))
        if len(inliers) == 0:
            evidence.reason = "no_inliers"
            return evidence
        evidence.scale = float(np.median(inliers))
        inlier_mad = float(np.median(np.abs(inliers - evidence.scale)))
        evidence.dispersion = float(
            1.4826 * inlier_mad / max(abs(evidence.scale), 1e-9)
        )
        evidence.inlier_values = [float(value) for value in inliers]
        if evidence.inlier_ratio < min_inlier_ratio:
            evidence.reason = (
                f"low_inlier_ratio:{evidence.inlier_ratio:.3f}<"
                f"{min_inlier_ratio:.3f}"
            )
            return evidence
        if evidence.dispersion > max_dispersion:
            evidence.reason = (
                f"high_dispersion:{evidence.dispersion:.3f}>"
                f"{max_dispersion:.3f}"
            )
            return evidence
        evidence.valid = True
        return evidence

    def _trajectory_evidence(
        self,
        camera_points: Dict[int, np.ndarray],
        reference: np.ndarray,
    ) -> ScaleEvidence:
        """Estimate scale from denoised, long-baseline EEF displacement.

        Short pair distances divide by the difference of two noisy depth
        samples and are therefore heavily biased toward small scales.  A
        centered temporal median keeps real robot motion but suppresses
        isolated depth spikes; selecting a fraction of the episode's maximum
        metric baseline makes the ratio well-conditioned.
        """
        indices = sorted(camera_points)
        if not indices:
            return ScaleEvidence(
                name="trajectory",
                reason="too_few_samples:0<"
                f"{int(self.config.metric_min_pair_count)}",
            )

        window = max(
            1, int(getattr(
                self.config, "metric_trajectory_median_window", 5,
            )),
        )
        if window % 2 == 0:
            window += 1
        half_window = window // 2
        denoised: Dict[int, np.ndarray] = {}
        for frame_index in indices:
            # Only add symmetric temporal neighbours.  One-sided smoothing at
            # episode boundaries would shorten a genuinely linear trajectory
            # and bias its scale high.
            neighbours = [camera_points[frame_index]]
            for delta in range(1, half_window + 1):
                before = frame_index - delta
                after = frame_index + delta
                if before in camera_points and after in camera_points:
                    neighbours.extend(
                        (camera_points[before], camera_points[after])
                    )
            denoised[frame_index] = np.median(
                np.asarray(neighbours, dtype=np.float64), axis=0,
            )

        candidates: List[Tuple[float, float, float]] = []
        min_distance = float(self.config.metric_min_pair_distance_m)
        for offset, first in enumerate(indices):
            for second in indices[offset + 1:]:
                metric_distance = float(
                    np.linalg.norm(reference[second] - reference[first])
                )
                if metric_distance < min_distance:
                    continue
                raw_distance = float(
                    np.linalg.norm(denoised[second] - denoised[first])
                )
                if raw_distance <= 0.005:
                    continue
                candidates.append((
                    metric_distance,
                    raw_distance,
                    metric_distance / raw_distance,
                ))

        min_pairs = int(self.config.metric_min_pair_count)
        if not candidates:
            return ScaleEvidence(
                name="trajectory",
                reason=f"too_few_samples:0<{min_pairs}",
                diagnostics={
                    "temporal_median_window": window,
                    "candidate_pairs": 0,
                },
            )
        maximum_baseline = max(row[0] for row in candidates)
        baseline_fraction = float(np.clip(getattr(
            self.config, "metric_pair_baseline_fraction", 0.45,
        ), 0.0, 1.0))
        baseline_threshold = max(
            min_distance, baseline_fraction * maximum_baseline,
        )
        selected = [
            row for row in candidates if row[0] >= baseline_threshold
        ]
        # Very short episodes may not contain min_pairs above the fractional
        # threshold.  Use their longest valid pairs, never the shortest ones.
        if len(selected) < min_pairs and len(candidates) >= min_pairs:
            selected = sorted(
                candidates, key=lambda row: row[0], reverse=True,
            )[:min_pairs]
            baseline_threshold = min(row[0] for row in selected)

        evidence = self._robust_evidence(
            "trajectory",
            [row[2] for row in selected],
            min_samples=min_pairs,
            min_inlier_ratio=float(self.config.metric_min_inlier_ratio),
            max_dispersion=float(self.config.metric_max_dispersion),
        )
        evidence.diagnostics.update({
            "temporal_median_window": window,
            "candidate_pairs": len(candidates),
            "selected_long_baseline_pairs": len(selected),
            "maximum_metric_baseline_m": maximum_baseline,
            "minimum_selected_baseline_m": baseline_threshold,
            "baseline_fraction": baseline_fraction,
        })
        return evidence

    def _leave_one_frame_out_validation(
        self,
        pose_observations: Sequence[Tuple[int, float, float]],
        size_observations: Sequence[Tuple[int, float]],
    ) -> List[Tuple[int, float]]:
        """Validate fused scale on camera depths excluded from its fit.

        Each held-out frame is removed from both the pose-depth ratios and the
        CAD-size samples.  This matters because both signals consume the same
        native depth map and their per-frame errors are therefore correlated.
        The returned errors are absolute camera-z errors in metres.
        """
        relaxed_dispersion = float(getattr(
            self.config, "metric_cv_max_dispersion", 0.25,
        ))
        agreement_limit = float(self.config.metric_evidence_agreement)
        pose_min = max(4, int(getattr(
            self.config, "metric_pose_depth_min_frames", 8,
        )) - 1)
        size_min = max(4, int(self.config.metric_size_min_frames) - 1)
        errors: List[Tuple[int, float]] = []
        for held_frame, raw_depth, predicted_depth in pose_observations:
            pose_train = [
                predicted / max(raw, 1e-9)
                for frame_idx, raw, predicted in pose_observations
                if frame_idx != held_frame
            ]
            size_train = [
                value for frame_idx, value in size_observations
                if frame_idx != held_frame
            ]
            pose_fit = self._robust_evidence(
                "pose_depth_cv",
                pose_train,
                min_samples=pose_min,
                min_inlier_ratio=float(self.config.metric_min_inlier_ratio),
                max_dispersion=relaxed_dispersion,
            )
            size_fit = self._robust_evidence(
                "gripper_size_cv",
                size_train,
                min_samples=size_min,
                min_inlier_ratio=float(self.config.metric_min_inlier_ratio),
                max_dispersion=relaxed_dispersion,
            )
            if not pose_fit.valid or not size_fit.valid:
                continue
            high = max(float(pose_fit.scale), float(size_fit.scale))
            low = min(float(pose_fit.scale), float(size_fit.scale))
            if high / max(low, 1e-9) - 1.0 > agreement_limit:
                continue
            fold_scale = float(math.sqrt(
                float(pose_fit.scale) * float(size_fit.scale)
            ))
            errors.append((
                int(held_frame),
                abs(fold_scale * raw_depth - predicted_depth),
            ))
        return errors

    def _relaxed_trajectory_evidence(
        self,
        evidence: ScaleEvidence,
    ) -> ScaleEvidence:
        """Re-evaluate trajectory samples under the CV-only dispersion cap."""
        if evidence.valid:
            return evidence
        return self._robust_evidence(
            evidence.name,
            evidence.inlier_values,
            min_samples=int(self.config.metric_min_pair_count),
            min_inlier_ratio=float(self.config.metric_min_inlier_ratio),
            max_dispersion=float(getattr(
                self.config, "metric_cv_max_dispersion", 0.25,
            )),
        )

    def _leave_one_frame_out_pose_trajectory_validation(
        self,
        pose_observations: Sequence[Tuple[int, float, float]],
        camera_points: Dict[int, np.ndarray],
        reference: np.ndarray,
    ) -> List[Tuple[int, float]]:
        """Validate a pose/trajectory scale without fitting the held frame."""
        relaxed_dispersion = float(getattr(
            self.config, "metric_cv_max_dispersion", 0.25,
        ))
        agreement_limit = float(self.config.metric_evidence_agreement)
        pose_min = max(4, int(getattr(
            self.config, "metric_pose_depth_min_frames", 8,
        )) - 1)
        errors: List[Tuple[int, float]] = []
        for held_frame, raw_depth, predicted_depth in pose_observations:
            pose_train = [
                predicted / max(raw, 1e-9)
                for frame_idx, raw, predicted in pose_observations
                if frame_idx != held_frame
            ]
            pose_fit = self._robust_evidence(
                "pose_depth_cv",
                pose_train,
                min_samples=pose_min,
                min_inlier_ratio=float(self.config.metric_min_inlier_ratio),
                max_dispersion=relaxed_dispersion,
            )
            trajectory_fit = self._trajectory_evidence(
                {
                    frame_idx: point for frame_idx, point in camera_points.items()
                    if frame_idx != held_frame
                },
                reference,
            )
            trajectory_fit = self._relaxed_trajectory_evidence(
                trajectory_fit,
            )
            if not pose_fit.valid or not trajectory_fit.valid:
                continue
            high = max(float(pose_fit.scale), float(trajectory_fit.scale))
            low = min(float(pose_fit.scale), float(trajectory_fit.scale))
            if high / max(low, 1e-9) - 1.0 > agreement_limit:
                continue
            fold_scale = float(math.sqrt(
                float(pose_fit.scale) * float(trajectory_fit.scale)
            ))
            errors.append((
                int(held_frame),
                abs(fold_scale * raw_depth - predicted_depth),
            ))
        return errors

    def _validation_statistics(
        self,
        errors: Sequence[Any],
        minimum_frames: int,
    ) -> Dict[str, Any]:
        """Apply the 3 cm contract to frames and contiguous temporal blocks.

        Individual DA3 frames are noisy observations, not ground truth.  Errors
        above 3 cm are explicitly classified as outliers; their fraction is
        capped and four of five time-ordered block medians must pass.  Isolated
        spikes can therefore be ignored while sustained drift remains a hard
        failure even at the same raw outlier fraction.
        """
        indexed_errors: List[Tuple[int, float]] = []
        for fallback_index, item in enumerate(errors):
            if isinstance(item, (tuple, list)) and len(item) >= 2:
                frame_index, value = item[0], item[1]
            else:
                frame_index, value = fallback_index, item
            try:
                frame_index = int(frame_index)
                value = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value >= 0.0:
                indexed_errors.append((frame_index, value))
        indexed_errors.sort(key=lambda row: row[0])
        values = np.asarray(
            [value for _, value in indexed_errors], dtype=np.float64,
        )
        count = int(len(values))
        if count == 0:
            return {
                "accepted": False,
                "count": 0,
                "inlier_count": 0,
                "outlier_count": 0,
                "inlier_fraction": 0.0,
                "median_m": float("inf"),
                "p95_m": float("inf"),
                "raw_p95_m": float("inf"),
                "block_count": 0,
                "passing_blocks": 0,
                "block_fraction": 0.0,
                "block_medians_m": [],
                "frame_errors_m": [],
            }

        ordered = np.sort(values)
        raw_p95 = float(np.percentile(ordered, 95))
        limit = float(getattr(
            self.config, "metric_validation_3d_p95_m", 0.03,
        ))
        maximum_fraction = float(np.clip(getattr(
            self.config, "metric_validation_max_outlier_fraction", 0.20,
        ), 0.0, 0.49))
        maximum_trim = min(
            int(np.floor(maximum_fraction * count)),
            max(0, count - int(minimum_frames)),
        )
        validation_inliers = ordered[ordered <= limit]
        inlier_count = int(len(validation_inliers))
        outlier_count = int(count - inlier_count)
        frame_majority_accepted = bool(
            inlier_count >= minimum_frames
            and outlier_count <= maximum_trim
        )
        requested_blocks = max(1, int(getattr(
            self.config, "metric_validation_temporal_blocks", 5,
        )))
        block_count = min(requested_blocks, count)
        blocks = np.array_split(np.arange(count), block_count)
        block_medians = [
            float(np.median(values[indices]))
            for indices in blocks if len(indices)
        ]
        passing_blocks = int(sum(value <= limit for value in block_medians))
        required_blocks = min(
            len(block_medians),
            max(1, int(getattr(
                self.config, "metric_validation_min_passing_blocks", 4,
            ))),
        )
        temporal_accepted = bool(
            len(block_medians) == requested_blocks
            and passing_blocks >= required_blocks
        )
        accepted = bool(frame_majority_accepted and temporal_accepted)
        # On success the robust statistic describes only explicitly admitted
        # <=3 cm frames.  On failure it describes the best subset permitted by
        # the outlier budget, so its p95 remains above the limit rather than
        # disguising an over-budget failure.
        selected = (
            validation_inliers
            if accepted else ordered[:count - maximum_trim]
        )
        return {
            "accepted": bool(accepted),
            "count": count,
            "inlier_count": inlier_count,
            "outlier_count": int(outlier_count),
            "inlier_fraction": float(inlier_count / max(count, 1)),
            "median_m": float(np.median(selected)),
            "p95_m": float(np.percentile(selected, 95)),
            "raw_p95_m": raw_p95,
            "block_count": int(len(block_medians)),
            "passing_blocks": passing_blocks,
            "block_fraction": float(
                passing_blocks / max(len(block_medians), 1)
            ),
            "block_medians_m": block_medians,
            "frame_errors_m": [
                {"frame_index": int(frame), "error_m": float(value)}
                for frame, value in indexed_errors
            ],
        }

    @staticmethod
    def _record_validation_statistics(
        result: MetricCalibrationResult,
        statistics: Dict[str, Any],
    ) -> None:
        result.validation_frames = int(statistics["count"])
        result.validation_inlier_frames = int(statistics["inlier_count"])
        result.validation_outlier_frames = int(statistics["outlier_count"])
        result.validation_inlier_fraction = float(
            statistics["inlier_fraction"]
        )
        result.validation_3d_median_m = float(statistics["median_m"])
        result.validation_3d_p95_m = float(statistics["p95_m"])
        result.validation_3d_raw_p95_m = float(statistics["raw_p95_m"])
        result.validation_block_count = int(statistics["block_count"])
        result.validation_passing_blocks = int(statistics["passing_blocks"])
        result.validation_block_fraction = float(
            statistics["block_fraction"]
        )
        result.validation_block_medians_m = [
            float(value) for value in statistics["block_medians_m"]
        ]
        result.validation_frame_errors_m = list(
            statistics["frame_errors_m"]
        )

    @staticmethod
    def _model_errors(
        observations: Sequence[Tuple[int, float, float]],
        scale: float,
        bias: float = 0.0,
    ) -> List[Tuple[int, float]]:
        return [
            (
                int(frame_index),
                abs(float(scale) * float(raw_depth) + float(bias)
                    - float(predicted_depth)),
            )
            for frame_index, raw_depth, predicted_depth in observations
        ]

    def _fit_pose_scale(
        self,
        observations: Sequence[Tuple[int, float, float]],
    ) -> Dict[str, Any]:
        ratios = np.asarray([
            predicted / max(raw, 1e-9)
            for _, raw, predicted in observations
            if math.isfinite(raw) and math.isfinite(predicted)
            and raw > 0.01 and predicted > 0.01
        ], dtype=np.float64)
        minimum = max(4, int(getattr(
            self.config, "metric_pose_depth_min_frames", 8,
        )))
        if len(ratios) < minimum:
            return {
                "valid": False,
                "reason": f"too_few_samples:{len(ratios)}<{minimum}",
            }
        median = float(np.median(ratios))
        mad = float(np.median(np.abs(ratios - median)))
        tolerance = max(0.05 * abs(median), 3.0 * 1.4826 * mad)
        inliers = ratios[np.abs(ratios - median) <= tolerance]
        if len(inliers) < minimum:
            return {
                "valid": False,
                "reason": f"too_few_inliers:{len(inliers)}<{minimum}",
            }
        scale = float(np.median(inliers))
        valid = bool(
            float(self.config.metric_scale_min)
            <= scale
            <= float(self.config.metric_scale_max)
        )
        return {
            "valid": valid,
            "scale": scale,
            "bias_m": 0.0,
            "n_samples": int(len(ratios)),
            "n_inliers": int(len(inliers)),
            "reason": None if valid else "scale_out_of_range",
        }

    def _fit_pose_affine(
        self,
        observations: Sequence[Tuple[int, float, float]],
        *,
        minimum_depth_span_m: Optional[float] = None,
        minimum_frames: Optional[int] = None,
    ) -> Dict[str, Any]:
        rows = np.asarray([
            (raw, predicted)
            for _, raw, predicted in observations
            if math.isfinite(raw) and math.isfinite(predicted)
            and raw > 0.01 and predicted > 0.01
        ], dtype=np.float64)
        minimum_frames = int(
            minimum_frames
            if minimum_frames is not None else getattr(
                self.config, "metric_affine_min_frames", 12,
            )
        )
        if len(rows) < minimum_frames:
            return {
                "valid": False,
                "reason": f"too_few_samples:{len(rows)}<{minimum_frames}",
            }
        raw = rows[:, 0]
        predicted = rows[:, 1]
        true_span = float(np.max(predicted) - np.min(predicted))
        required_span = float(
            minimum_depth_span_m
            if minimum_depth_span_m is not None else getattr(
                self.config, "metric_affine_min_depth_span_m", 0.08,
            )
        )
        if true_span < required_span:
            return {
                "valid": False,
                "reason": (
                    f"true_depth_span:{true_span:.4f}<{required_span:.4f}"
                ),
                "true_depth_span_m": true_span,
            }

        design = np.column_stack([raw, np.ones(len(raw), dtype=np.float64)])
        keep = np.ones(len(raw), dtype=bool)
        coefficients = np.array([1.0, 0.0], dtype=np.float64)
        for _ in range(4):
            if int(keep.sum()) < minimum_frames:
                break
            coefficients, _, _, _ = np.linalg.lstsq(
                design[keep], predicted[keep], rcond=None,
            )
            residual = predicted - design @ coefficients
            center = float(np.median(residual[keep]))
            mad = float(np.median(np.abs(residual[keep] - center)))
            tolerance = max(0.01, 3.0 * 1.4826 * mad)
            next_keep = np.abs(residual - center) <= tolerance
            if np.array_equal(next_keep, keep):
                break
            keep = next_keep
        if int(keep.sum()) < minimum_frames:
            return {
                "valid": False,
                "reason": (
                    f"too_few_inliers:{int(keep.sum())}<{minimum_frames}"
                ),
                "true_depth_span_m": true_span,
            }
        coefficients, _, _, _ = np.linalg.lstsq(
            design[keep], predicted[keep], rcond=None,
        )
        scale, bias = (float(coefficients[0]), float(coefficients[1]))
        corrected = scale * raw + bias
        median_raw = float(np.median(raw))
        effective_scale = float(
            (scale * median_raw + bias) / max(median_raw, 1e-9)
        )
        maximum_bias = float(getattr(
            self.config, "metric_affine_max_abs_bias_m", 0.05,
        ))
        valid = bool(
            float(self.config.metric_scale_min)
            <= scale
            <= float(self.config.metric_scale_max)
            and abs(bias) <= maximum_bias
            and np.isfinite(corrected).all()
            and np.all(corrected > 0.01)
        )
        return {
            "valid": valid,
            "scale": scale,
            "bias_m": bias,
            "effective_scale": effective_scale,
            "n_samples": int(len(rows)),
            "n_inliers": int(keep.sum()),
            "true_depth_span_m": true_span,
            "residual_median_m": float(np.median(
                np.abs(predicted - corrected)
            )),
            "reason": None if valid else "affine_constraints_failed",
        }

    def _blocked_pose_model_validation(
        self,
        observations: Sequence[Tuple[int, float, float]],
        model_type: str,
    ) -> Dict[str, Any]:
        ordered = sorted(observations, key=lambda row: int(row[0]))
        requested_blocks = max(1, int(getattr(
            self.config, "metric_validation_temporal_blocks", 5,
        )))
        if len(ordered) < requested_blocks:
            return {
                "valid": False,
                "reason": f"too_few_blocks:{len(ordered)}<{requested_blocks}",
                "errors": [],
                "fold_models": [],
            }
        block_indices = np.array_split(np.arange(len(ordered)), requested_blocks)
        errors: List[Tuple[int, float]] = []
        fold_models: List[Dict[str, Any]] = []
        for block_index, held_indices in enumerate(block_indices):
            held_set = set(int(value) for value in held_indices)
            train = [
                row for index, row in enumerate(ordered)
                if index not in held_set
            ]
            if model_type == "affine":
                fold_model = self._fit_pose_affine(
                    train,
                    minimum_depth_span_m=0.60 * float(getattr(
                        self.config, "metric_affine_min_depth_span_m", 0.08,
                    )),
                    minimum_frames=max(8, int(math.floor(
                        0.60 * int(getattr(
                            self.config, "metric_affine_min_frames", 12,
                        ))
                    ))),
                )
            else:
                fold_model = self._fit_pose_scale(train)
            fold_models.append({"block": block_index, **fold_model})
            if not fold_model.get("valid"):
                return {
                    "valid": False,
                    "reason": (
                        f"fold_{block_index}:"
                        f"{fold_model.get('reason', 'fit_failed')}"
                    ),
                    "errors": errors,
                    "fold_models": fold_models,
                }
            for held_index in held_indices:
                frame, raw, predicted = ordered[int(held_index)]
                error = abs(
                    float(fold_model["scale"]) * float(raw)
                    + float(fold_model.get("bias_m", 0.0))
                    - float(predicted)
                )
                errors.append((int(frame), float(error)))
        statistics = self._validation_statistics(
            errors,
            int(getattr(self.config, "metric_validation_min_frames", 6)),
        )
        return {
            "valid": True,
            "errors": errors,
            "statistics": statistics,
            "fold_models": fold_models,
        }

    def _affine_candidate(
        self,
        observations: Sequence[Tuple[int, float, float]],
        consensus_scale: float,
    ) -> Dict[str, Any]:
        diagnostics: Dict[str, Any] = {"accepted": False}
        if not bool(getattr(self.config, "metric_affine_enabled", True)):
            diagnostics["reason"] = "disabled"
            return diagnostics
        full_model = self._fit_pose_affine(observations)
        diagnostics["full_model"] = full_model
        if not full_model.get("valid"):
            diagnostics["reason"] = full_model.get("reason")
            return diagnostics
        scale_cv = self._blocked_pose_model_validation(observations, "scale")
        affine_cv = self._blocked_pose_model_validation(observations, "affine")
        diagnostics["scale_block_cv"] = scale_cv
        diagnostics["affine_block_cv"] = affine_cv
        if not scale_cv.get("valid") or not affine_cv.get("valid"):
            diagnostics["reason"] = "blocked_cv_fit_failed"
            return diagnostics
        scale_statistics = scale_cv["statistics"]
        affine_statistics = affine_cv["statistics"]
        baseline_median = float(scale_statistics["median_m"])
        affine_median = float(affine_statistics["median_m"])
        absolute_improvement = baseline_median - affine_median
        relative_improvement = absolute_improvement / max(
            baseline_median, 1e-9,
        )
        effective = float(full_model["effective_scale"])
        agreement = (
            max(effective, float(consensus_scale))
            / max(min(effective, float(consensus_scale)), 1e-9)
            - 1.0
        )
        diagnostics.update({
            "absolute_improvement_m": float(absolute_improvement),
            "relative_improvement": float(relative_improvement),
            "effective_scale_consensus_disagreement": float(agreement),
        })
        accepted = bool(
            affine_statistics["accepted"]
            and absolute_improvement >= float(getattr(
                self.config, "metric_affine_min_improvement_m", 0.005,
            ))
            and relative_improvement >= float(getattr(
                self.config,
                "metric_affine_min_improvement_fraction",
                0.20,
            ))
            and agreement <= float(getattr(
                self.config,
                "metric_affine_effective_scale_agreement",
                0.15,
            ))
        )
        diagnostics["accepted"] = accepted
        diagnostics["reason"] = None if accepted else "no_clear_blocked_cv_win"
        return diagnostics

    def _identity_or_unverified(
        self,
        result: MetricCalibrationResult,
        observations: Sequence[Tuple[int, float, float]],
        *,
        rejection_stage: str,
        rejection_reason: str,
    ) -> MetricCalibrationResult:
        minimum = int(getattr(
            self.config, "metric_validation_min_frames", 6,
        ))
        identity_statistics = self._validation_statistics(
            self._model_errors(observations, 1.0, 0.0), minimum,
        )
        rejected_candidate = {
            "stage": rejection_stage,
            "reason": rejection_reason,
        }
        if result.validation_frames:
            rejected_candidate["validation"] = {
                "frames": int(result.validation_frames),
                "inlier_frames": int(result.validation_inlier_frames),
                "outlier_frames": int(result.validation_outlier_frames),
                "median_m": _finite_float(result.validation_3d_median_m),
                "p95_m": _finite_float(result.validation_3d_p95_m),
                "raw_p95_m": _finite_float(result.validation_3d_raw_p95_m),
                "passing_blocks": int(result.validation_passing_blocks),
                "block_count": int(result.validation_block_count),
                "block_medians_m": list(
                    result.validation_block_medians_m
                ),
            }
        result.model_diagnostics["rejected_candidate"] = rejected_candidate
        result.model_diagnostics["identity_validation"] = identity_statistics
        if (
            len(observations) >= minimum
            and identity_statistics["accepted"]
        ):
            result.status = "identity"
            result.metric_verified = True
            result.model_type = "native_identity"
            result.applied_scale = 1.0
            result.applied_bias_m = 0.0
            result.scale_source = "pose_depth_identity"
            result.rejection_stage = None
            result.rejection_reason = None
            result.validation_method = "fixed_identity_pose_depth_temporal_blocks"
            self._record_validation_statistics(result, identity_statistics)
            result.cross_validated_weak = bool(
                result.validation_outlier_frames > 0
                or result.validation_passing_blocks
                < result.validation_block_count
            )
            return result

        result.status = "native_unverified"
        result.metric_verified = False
        result.model_type = "native"
        result.applied_scale = 1.0
        result.applied_bias_m = 0.0
        result.rejection_stage = rejection_stage
        result.rejection_reason = rejection_reason
        if len(observations):
            result.validation_method = "fixed_identity_pose_depth_temporal_blocks"
            self._record_validation_statistics(result, identity_statistics)
        return result

    def calibrate(
        self,
        *,
        depth_maps: Sequence[Optional[np.ndarray]],
        confidence_maps: Optional[Sequence[Optional[np.ndarray]]],
        eef_reference_positions: np.ndarray,
        eef_points_2d: np.ndarray,
        eef_visibility: np.ndarray,
        eef_masks: Optional[Sequence[Optional[np.ndarray]]],
        intrinsics: np.ndarray,
        image_shape: Tuple[int, int],
        gripper_cad_masks: Optional[
            Sequence[Optional[np.ndarray]]
        ] = None,
        gripper_openings: Optional[np.ndarray] = None,
        eef_predicted_camera_depths: Optional[np.ndarray] = None,
        eef_quaternions: Optional[np.ndarray] = None,
        camera_to_base_rotation: Optional[np.ndarray] = None,
        intrinsics_source: Optional[str] = None,
    ) -> MetricCalibrationResult:
        cad_info = robot_cad_provenance(self.dataset_name) or {}
        mode = str(getattr(self.config, "metric_calibration_mode", "off"))
        if mode != "gripper_consensus":
            return MetricCalibrationResult(
                status="disabled", rejection_reason=f"mode:{mode}",
                robot_cad=cad_info, intrinsics_source=intrinsics_source,
            )
        if not self.size_calibrator.enabled:
            return MetricCalibrationResult(
                status="unsupported_dataset",
                rejection_reason=f"no_gripper_cad:{self.dataset_name}",
                robot_cad=cad_info, intrinsics_source=intrinsics_source,
            )

        points = self._primary_points(eef_points_2d)
        visible = self._primary_visibility(eef_visibility)
        reference = np.asarray(eef_reference_positions, dtype=np.float64)
        frame_count = min(len(depth_maps), len(points), len(visible), len(reference))
        camera_points: Dict[int, np.ndarray] = {}
        size_scales: List[float] = []
        pose_depth_ratios: List[float] = []
        size_scale_observations: List[Tuple[int, float]] = []
        pose_depth_observations: List[Tuple[int, float, float]] = []
        cad_measurements: List[Dict[str, Any]] = []

        for frame_idx in range(frame_count):
            depth = depth_maps[frame_idx]
            if depth is None or not visible[frame_idx] or not np.isfinite(points[frame_idx]).all():
                continue
            depth = np.asarray(depth, dtype=np.float64)
            k_depth = self._scale_intrinsics(intrinsics, image_shape, depth.shape)
            uv = np.asarray(points[frame_idx], dtype=np.float64).copy()
            uv[0] *= depth.shape[1] / max(float(image_shape[1]), 1.0)
            uv[1] *= depth.shape[0] / max(float(image_shape[0]), 1.0)
            confidence = (
                confidence_maps[frame_idx]
                if confidence_maps is not None and frame_idx < len(confidence_maps)
                else None
            )
            anchor_mask = (
                eef_masks[frame_idx]
                if eef_masks is not None and frame_idx < len(eef_masks)
                else None
            )
            sample = self._anchor_sample(
                depth, confidence, anchor_mask, uv, k_depth,
            )
            if sample is None:
                continue
            camera_points[frame_idx] = sample[0]
            if (
                eef_predicted_camera_depths is not None
                and frame_idx < len(eef_predicted_camera_depths)
            ):
                predicted_depth = float(
                    eef_predicted_camera_depths[frame_idx]
                )
                if np.isfinite(predicted_depth) and predicted_depth > 0.01:
                    pose_depth_observations.append((
                        frame_idx, float(sample[1]), predicted_depth,
                    ))
                    pose_depth_ratios.append(
                        predicted_depth / max(float(sample[1]), 1e-9)
                    )

            cad_mask = (
                gripper_cad_masks[frame_idx]
                if gripper_cad_masks is not None
                and frame_idx < len(gripper_cad_masks)
                else anchor_mask
            )
            resized_mask = self._resize_mask(cad_mask, depth.shape)
            if resized_mask is None or resized_mask.sum() < 50:
                continue
            valid_depth = np.isfinite(depth) & (depth > 0.01) & (depth < 10.0)
            valid_depth &= resized_mask
            valid_depth = self._confidence_filter(valid_depth, confidence)
            filtered_depth = np.where(valid_depth, depth, 0.0).astype(np.float32)
            opening = (
                float(np.clip(gripper_openings[frame_idx], 0.0, 1.0))
                if gripper_openings is not None and frame_idx < len(gripper_openings)
                and np.isfinite(gripper_openings[frame_idx]) else None
            )
            scale = self.size_calibrator.compute_scale_from_eef_region(
                eef_mask=valid_depth,
                eef_keypoint=uv,
                depth=filtered_depth,
                intrinsics=k_depth,
                gripper_opening=opening,
                eef_quaternion_wxyz=(
                    eef_quaternions[frame_idx]
                    if eef_quaternions is not None
                    and frame_idx < len(eef_quaternions)
                    else None
                ),
                camera_to_base_rotation=camera_to_base_rotation,
                return_none_on_failure=True,
            )
            measurement_diagnostics = dict(
                self.size_calibrator.last_measurement_diagnostics
            )
            measurement_diagnostics["frame_idx"] = int(frame_idx)
            cad_measurements.append(measurement_diagnostics)
            if (
                scale is not None
                and np.isfinite(scale)
                and float(self.config.metric_scale_min) <= scale <= float(self.config.metric_scale_max)
            ):
                size_scales.append(float(scale))
                size_scale_observations.append((frame_idx, float(scale)))

        trajectory = self._trajectory_evidence(camera_points, reference)
        pose_depth = self._robust_evidence(
            "pose_depth",
            pose_depth_ratios,
            min_samples=int(getattr(
                self.config, "metric_pose_depth_min_frames", 8,
            )),
            min_inlier_ratio=float(self.config.metric_min_inlier_ratio),
            max_dispersion=float(self.config.metric_max_dispersion),
        )
        gripper_size = self._robust_evidence(
            "gripper_size",
            size_scales,
            min_samples=int(self.config.metric_size_min_frames),
            min_inlier_ratio=float(self.config.metric_min_inlier_ratio),
            max_dispersion=float(self.config.metric_max_dispersion),
        )
        result = MetricCalibrationResult(
            status="insufficient_evidence",
            trajectory=trajectory,
            pose_depth=pose_depth,
            gripper_size=gripper_size,
            valid_frames=len(camera_points),
            intrinsics_source=intrinsics_source,
            robot_cad={
                **cad_info,
                "mask_source": (
                    "dedicated_sam31"
                    if gripper_cad_masks is not None else "eef_tracker"
                ),
                "measurement_frames": len(cad_measurements),
                "accepted_measurement_frames": len(size_scales),
                "measurement_method_counts": {
                    method: sum(
                        item.get("method") == method
                        for item in cad_measurements
                    )
                    for method in sorted({
                        str(item.get("method", "unknown"))
                        for item in cad_measurements
                    })
                },
                "frame_diagnostics": cad_measurements,
            },
        )
        min_frames = int(self.config.metric_min_valid_frames)
        if len(camera_points) < min_frames:
            result.status = "native_unverified"
            result.rejection_stage = "insufficient_evidence"
            result.rejection_reason = (
                f"too_few_valid_frames:{len(camera_points)}<{min_frames}"
            )
            return result
        # A calibrated 2D PnP pose predicts the metric camera-space depth of
        # the tracked gripper anchor directly.  Comparing that absolute depth
        # with DA3 is much better conditioned than dividing two small noisy
        # trajectory displacements.  Keep the pairwise trajectory fit as a
        # diagnostic and backwards-compatible fallback when pose depths were
        # not supplied by a caller.
        pose_depth_requested = eef_predicted_camera_depths is not None
        metric_anchor = pose_depth if pose_depth_requested else trajectory
        result.scale_source = (
            "pose_depth+gripper_size"
            if pose_depth_requested else "trajectory+gripper_size"
        )
        accepted_anchor = metric_anchor
        accepted_size = gripper_size
        relaxed_evidence_used = False
        relaxed_dispersion = float(getattr(
            self.config, "metric_cv_max_dispersion", 0.25,
        ))
        strict_evidence = bool(metric_anchor.valid and gripper_size.valid)
        if not strict_evidence:
            # A single sensor's marginal frame-to-frame dispersion should not
            # force an unverified identity scale when the two independent
            # scale medians agree.  Admit it only as weak evidence here; the
            # leave-one-frame-out 3D test below is the actual acceptance gate.
            accepted_anchor = self._robust_evidence(
                metric_anchor.name,
                pose_depth_ratios if pose_depth_requested else (
                    metric_anchor.inlier_values
                ),
                min_samples=int(getattr(
                    self.config, "metric_pose_depth_min_frames", 8,
                )) if pose_depth_requested else int(
                    self.config.metric_min_pair_count
                ),
                min_inlier_ratio=float(self.config.metric_min_inlier_ratio),
                max_dispersion=relaxed_dispersion,
            )
            accepted_size = self._robust_evidence(
                "gripper_size",
                size_scales,
                min_samples=int(self.config.metric_size_min_frames),
                min_inlier_ratio=float(self.config.metric_min_inlier_ratio),
                max_dispersion=relaxed_dispersion,
            )
        max_agreement = float(self.config.metric_evidence_agreement)
        pose_size_ready = bool(
            accepted_anchor.valid and accepted_size.valid
        )
        pose_size_agreement = float("inf")
        if pose_size_ready:
            high = max(
                float(accepted_anchor.scale), float(accepted_size.scale),
            )
            low = min(
                float(accepted_anchor.scale), float(accepted_size.scale),
            )
            pose_size_agreement = high / max(low, 1e-9) - 1.0

        validation_pair = "pose_size"
        confidence_primary = accepted_anchor
        confidence_secondary = accepted_size
        if pose_size_ready and pose_size_agreement <= max_agreement:
            agreement = pose_size_agreement
            scale = float(math.sqrt(
                float(accepted_anchor.scale) * float(accepted_size.scale)
            ))
            relaxed_evidence_used = not strict_evidence
        else:
            # A SAM mask can contain only a fraction of the physical gripper;
            # its CAD scale is then a censored sanity bound, not an unbiased
            # point estimate.  When absolute pose-depth and long-baseline EEF
            # trajectory agree, use that pair while still requiring the CAD
            # estimate to lie inside a wider partial-visibility bound.  This is
            # always weak and must pass independent held-out 3-D validation.
            accepted_trajectory = self._relaxed_trajectory_evidence(
                trajectory,
            )
            cad_bound_available = bool(accepted_size.valid)
            pose_trajectory_ready = bool(
                pose_depth_requested
                and accepted_anchor.valid
                and accepted_trajectory.valid
            )
            pose_trajectory_agreement = float("inf")
            size_bound_disagreement = float("nan")
            pose_trajectory_scale = float("nan")
            if pose_trajectory_ready:
                high = max(
                    float(accepted_anchor.scale),
                    float(accepted_trajectory.scale),
                )
                low = min(
                    float(accepted_anchor.scale),
                    float(accepted_trajectory.scale),
                )
                pose_trajectory_agreement = high / max(low, 1e-9) - 1.0
                pose_trajectory_scale = float(math.sqrt(
                    float(accepted_anchor.scale)
                    * float(accepted_trajectory.scale)
                ))
                if cad_bound_available:
                    size_high = max(
                        pose_trajectory_scale, float(accepted_size.scale),
                    )
                    size_low = min(
                        pose_trajectory_scale, float(accepted_size.scale),
                    )
                    size_bound_disagreement = (
                        size_high / max(size_low, 1e-9) - 1.0
                    )
            partial_size_limit = float(getattr(
                self.config, "metric_partial_size_max_disagreement", 0.30,
            ))
            if (
                not pose_trajectory_ready
                or pose_trajectory_agreement > max_agreement
                or (
                    cad_bound_available
                    and size_bound_disagreement > partial_size_limit
                )
            ):
                if not pose_depth_requested and math.isfinite(
                    pose_size_agreement
                ):
                    result.status = "native_unverified"
                    result.rejection_stage = "evidence_disagreement"
                    result.rejection_reason = (
                        f"relative_difference:{pose_size_agreement:.3f}>"
                        f"{max_agreement:.3f}"
                    )
                    return result
                available_reasons = [
                    evidence.reason
                    for evidence in (metric_anchor, trajectory, gripper_size)
                    if not evidence.valid and evidence.reason
                ]
                disagreement_reason = ";".join(available_reasons) or (
                    "pose_size_relative_difference:"
                    f"{pose_size_agreement:.3f}>{max_agreement:.3f};"
                    "pose_trajectory_relative_difference:"
                    f"{pose_trajectory_agreement:.3f}>{max_agreement:.3f};"
                    "partial_size_relative_difference:"
                    f"{size_bound_disagreement:.3f}>{partial_size_limit:.3f}"
                )
                return self._identity_or_unverified(
                    result,
                    pose_depth_observations,
                    rejection_stage="evidence_disagreement",
                    rejection_reason=disagreement_reason,
                )
            validation_pair = "pose_trajectory"
            if cad_bound_available:
                result.scale_source = (
                    "pose_depth+trajectory+gripper_size_partial_bound"
                )
                result.gripper_size.diagnostics.update({
                    "used_as_partial_visibility_bound": True,
                    "partial_visibility_relative_difference": float(
                        size_bound_disagreement
                    ),
                    "partial_visibility_limit": partial_size_limit,
                })
            else:
                # CAD axes that point into the camera or masks that expose
                # only a fragment are censored measurements, not evidence for
                # identity.  A trusted absolute pose-depth fit may still be
                # paired with the long-baseline trajectory, but only through
                # the leave-one-frame-out 3-D validation below.
                result.scale_source = "pose_depth+trajectory+cad_censored"
                result.robot_cad["used_as_point_estimate"] = False
                result.robot_cad["censor_reason"] = (
                    accepted_size.reason or "no_reliable_cad_extent"
                )
            agreement = pose_trajectory_agreement
            scale = pose_trajectory_scale
            confidence_primary = accepted_anchor
            confidence_secondary = accepted_trajectory
            relaxed_evidence_used = True

        result.evidence_agreement = float(agreement)
        scale_min = float(self.config.metric_scale_min)
        scale_max = float(self.config.metric_scale_max)
        boundary_tolerance = 1e-3
        if (
            scale < scale_min * (1.0 - boundary_tolerance)
            or scale > scale_max * (1.0 + boundary_tolerance)
        ):
            return self._identity_or_unverified(
                result,
                pose_depth_observations if pose_depth_requested else (),
                rejection_stage="out_of_range",
                rejection_reason=(
                    f"scale:{scale:.4f} not in [{scale_min},{scale_max}]"
                ),
            )
        scale = float(np.clip(scale, scale_min, scale_max))
        bias = 0.0
        affine_accepted = False

        if pose_depth_requested:
            if validation_pair == "pose_trajectory":
                validation_errors = (
                    self._leave_one_frame_out_pose_trajectory_validation(
                        pose_depth_observations,
                        camera_points,
                        reference,
                    )
                )
                result.validation_method = (
                    "leave_one_frame_out_pose_trajectory_depth_temporal_blocks"
                )
            else:
                validation_errors = self._leave_one_frame_out_validation(
                    pose_depth_observations,
                    size_scale_observations,
                )
                result.validation_method = (
                    "leave_one_frame_out_pose_size_depth_temporal_blocks"
                )
            minimum_validation = int(getattr(
                self.config, "metric_validation_min_frames", 6,
            ))
            validation_statistics = self._validation_statistics(
                validation_errors, minimum_validation,
            )
            self._record_validation_statistics(
                result, validation_statistics,
            )
            affine_diagnostics = self._affine_candidate(
                pose_depth_observations, scale,
            )
            result.model_diagnostics["affine_candidate"] = affine_diagnostics
            if affine_diagnostics.get("accepted"):
                affine_model = affine_diagnostics["full_model"]
                scale = float(affine_model["scale"])
                bias = float(affine_model["bias_m"])
                affine_statistics = affine_diagnostics[
                    "affine_block_cv"
                ]["statistics"]
                validation_statistics = affine_statistics
                self._record_validation_statistics(
                    result, validation_statistics,
                )
                result.validation_method = (
                    "leave_one_temporal_block_out_pose_depth_affine"
                )
                result.scale_source = (
                    f"{result.scale_source}+pose_depth_affine_block_cv"
                )
                affine_accepted = True
            if result.validation_frames < minimum_validation:
                return self._identity_or_unverified(
                    result,
                    pose_depth_observations,
                    rejection_stage="validation_failed",
                    rejection_reason=(
                        "too_few_3d_validation_frames:"
                        f"{result.validation_frames}<{minimum_validation}"
                    ),
                )
            validation_limit = float(getattr(
                self.config, "metric_validation_3d_p95_m", 0.03,
            ))
            if not validation_statistics["accepted"] and not affine_accepted:
                alternative_accepted = False
                if validation_pair == "pose_size":
                    alternative_trajectory = (
                        self._relaxed_trajectory_evidence(trajectory)
                    )
                    if (
                        accepted_anchor.valid
                        and accepted_size.valid
                        and alternative_trajectory.valid
                    ):
                        pair_high = max(
                            float(accepted_anchor.scale),
                            float(alternative_trajectory.scale),
                        )
                        pair_low = min(
                            float(accepted_anchor.scale),
                            float(alternative_trajectory.scale),
                        )
                        alternative_agreement = (
                            pair_high / max(pair_low, 1e-9) - 1.0
                        )
                        alternative_scale = float(math.sqrt(
                            float(accepted_anchor.scale)
                            * float(alternative_trajectory.scale)
                        ))
                        size_high = max(
                            alternative_scale, float(accepted_size.scale),
                        )
                        size_low = min(
                            alternative_scale, float(accepted_size.scale),
                        )
                        size_bound_disagreement = (
                            size_high / max(size_low, 1e-9) - 1.0
                        )
                        partial_size_limit = float(getattr(
                            self.config,
                            "metric_partial_size_max_disagreement",
                            0.30,
                        ))
                        alternative_errors = (
                            self._leave_one_frame_out_pose_trajectory_validation(
                                pose_depth_observations,
                                camera_points,
                                reference,
                            )
                        )
                        alternative_statistics = self._validation_statistics(
                            alternative_errors, minimum_validation,
                        )
                        alternative_p95 = float(
                            alternative_statistics["p95_m"]
                        )
                        alternative_accepted = bool(
                            alternative_agreement <= max_agreement
                            and size_bound_disagreement <= partial_size_limit
                            and scale_min <= alternative_scale <= scale_max
                            and alternative_statistics["accepted"]
                        )
                        if alternative_accepted:
                            scale = alternative_scale
                            agreement = alternative_agreement
                            result.evidence_agreement = float(agreement)
                            result.scale_source = (
                                "pose_depth+trajectory+"
                                "gripper_size_partial_bound"
                            )
                            result.validation_method = (
                                "leave_one_frame_out_pose_trajectory_depth_"
                                "temporal_blocks"
                            )
                            self._record_validation_statistics(
                                result, alternative_statistics,
                            )
                            result.gripper_size.diagnostics.update({
                                "used_as_partial_visibility_bound": True,
                                "partial_visibility_relative_difference": (
                                    float(size_bound_disagreement)
                                ),
                                "partial_visibility_limit": (
                                    partial_size_limit
                                ),
                                "primary_pose_size_validation_p95_m": float(
                                    validation_statistics["p95_m"]
                                ),
                                "primary_pose_size_validation_raw_p95_m": float(
                                    validation_statistics["raw_p95_m"]
                                ),
                            })
                            result.trajectory.diagnostics[
                                "accepted_by_3d_cross_validation"
                            ] = True
                            confidence_secondary = alternative_trajectory
                            relaxed_evidence_used = True
                if not alternative_accepted:
                    return self._identity_or_unverified(
                        result,
                        pose_depth_observations,
                        rejection_stage="validation_failed",
                        rejection_reason=(
                            "validation_3d_temporal:"
                            f"p95={result.validation_3d_p95_m:.4f},"
                            f"limit={validation_limit:.4f},"
                            "blocks="
                            f"{result.validation_passing_blocks}/"
                            f"{result.validation_block_count},"
                            "inliers="
                            f"{result.validation_inlier_frames}/"
                            f"{result.validation_frames}"
                        ),
                    )
            result.cross_validated_weak = bool(
                relaxed_evidence_used
                or result.validation_outlier_frames > 0
                or affine_accepted
                or result.validation_passing_blocks
                < result.validation_block_count
            )
            if result.cross_validated_weak:
                confidence_primary.diagnostics[
                    "accepted_by_3d_cross_validation"
                ] = True
                confidence_secondary.diagnostics[
                    "accepted_by_3d_cross_validation"
                ] = True

        result.confidence = float(np.clip(
            min(
                confidence_primary.inlier_ratio,
                confidence_secondary.inlier_ratio,
            )
            * (1.0 - min(max(
                confidence_primary.dispersion,
                confidence_secondary.dispersion,
            ), 1.0))
            * (1.0 - min(agreement / max(max_agreement, 1e-9), 1.0)),
            0.0,
            1.0,
        ))
        if result.cross_validated_weak:
            result.confidence *= 0.75
        deadband = float(self.config.metric_identity_deadband)
        if pose_depth_requested:
            minimum_validation = int(getattr(
                self.config, "metric_validation_min_frames", 6,
            ))
            identity_statistics = self._validation_statistics(
                self._model_errors(pose_depth_observations, 1.0, 0.0),
                minimum_validation,
            )
            candidate_statistics = self._validation_statistics(
                self._model_errors(
                    pose_depth_observations, scale, bias,
                ),
                minimum_validation,
            )
            identity_median = float(identity_statistics["median_m"])
            candidate_median = float(candidate_statistics["median_m"])
            improvement_m = identity_median - candidate_median
            improvement_fraction = improvement_m / max(
                identity_median, 1e-9,
            )
            result.model_diagnostics["identity_comparison"] = {
                "identity": identity_statistics,
                "candidate": candidate_statistics,
                "absolute_improvement_m": float(improvement_m),
                "relative_improvement": float(improvement_fraction),
            }
            correction_is_small = bool(
                abs(scale - 1.0) <= deadband
                and abs(bias) <= float(getattr(
                    self.config, "metric_min_identity_improvement_m", 0.003,
                ))
            )
            if correction_is_small and identity_statistics["accepted"]:
                return self._identity_or_unverified(
                    result,
                    pose_depth_observations,
                    rejection_stage="identity_deadband",
                    rejection_reason="verified_identity_inside_deadband",
                )
            meaningful_improvement = bool(
                improvement_m >= float(getattr(
                    self.config, "metric_min_identity_improvement_m", 0.003,
                ))
                and improvement_fraction >= float(getattr(
                    self.config,
                    "metric_min_identity_improvement_fraction",
                    0.10,
                ))
            )
            if not meaningful_improvement:
                return self._identity_or_unverified(
                    result,
                    pose_depth_observations,
                    rejection_stage="no_identity_improvement",
                    rejection_reason=(
                        "candidate_identity_improvement:"
                        f"{improvement_m:.4f}m,"
                        f"{improvement_fraction:.3f}"
                    ),
                )
        elif abs(scale - 1.0) <= deadband:
            result.status = "identity"
            result.metric_verified = True
            result.model_type = "native_identity"
            result.applied_scale = 1.0
            result.applied_bias_m = 0.0
            return result
        result.status = "applied"
        result.metric_verified = True
        result.model_type = "affine" if affine_accepted else "scale"
        result.applied_scale = scale
        result.applied_bias_m = bias
        return result
