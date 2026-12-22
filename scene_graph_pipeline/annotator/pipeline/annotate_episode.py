"""
Episode Annotator - 主 Pipeline 协调器

薄封装层，复用所有现有模块，按顺序执行：
1. UnifiedLoader 加载 episode
2. EEFTracker 追踪末端执行器（可选）
3. SingleViewMetricPipeline 运行 3D 度量估计
4. SceneGraphBuilder3D 构建场景图
5. 保存 JSON 结果

Usage:
    python -m annotator.pipeline.annotate_episode --dataset bridge --episode 2
    python -m annotator.pipeline.annotate_episode --dataset fractal --episode 0 --no-eef
"""

import json
import logging
import argparse
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, Callable

from annotator.configs.pipeline_config import (
    PipelineConfig, get_default_config, SPAVLA_OUTPUT_ROOT,
)
from annotator.datasets.unified_loader import UnifiedDatasetLoader, EpisodeData
from annotator.utils.depth_client import DepthClient
from annotator.utils.grounded_sam2_client import GroundedSAM2Client
from annotator.utils.segmentation_backend import (
    build_segmentation_client,
    segmentation_backend_provenance,
)
from annotator.pipeline.metric_3d_single_image_wo_cam_cali import (
    SingleViewMetricPipeline, SingleViewMetricResult,
)
from annotator.pipeline.scene_graph.scene_graph_builder import SceneGraphBuilder3D
from annotator.pipeline.scene_graph.object_identifier import ObjectIdentifier
from annotator.pipeline.scene_graph.scene_3d_builder import Scene3DBuilder
from annotator.pipeline.scene_graph.hybrid_scene_graph import build_hybrid_scene_graph
from annotator.pipeline.scene_graph.episode_scene import stabilize_temporal_depths
from annotator.pipeline.scene_graph.temporal_object_graph import (
    MANIPULATED_OBJECT_VALIDATION_VERSION,
    metric_scene_graph_rejection,
    validate_scene_graph_v3,
)
from annotator.visualization.episode_objects import (
    RobotOccluderTrack,
    build_temporal_analysis_with_target_recovery,
    choose_instance_seed_frame,
    discover_and_track_instances,
    discover_and_track_instances_every_frame,
    flag_robot_overlapping_instances,
    instances_to_segmentation_result,
    instance_tracking_maps,
    resolve_reference_frames,
    track_robot_occluder_masks,
)
from annotator.utils.instruction_objects import (
    infer_object_prompts_from_instruction,
    resolve_fractal_interaction_target,
)
from annotator.utils.logger import setup_logger

logger = logging.getLogger(__name__)


class EpisodeAnnotator:
    """Episode-level annotation orchestrator."""

    def __init__(
        self,
        config: PipelineConfig,
        depth_client: DepthClient,
        gsam2_client: GroundedSAM2Client,
        object_identifier: Optional[ObjectIdentifier] = None,
        cotracker_client=None,
        enable_eef: bool = True,
        enable_scene_graph: bool = True,
        logger: Optional[logging.Logger] = None,
    ):
        self.config = config
        self.logger = logger or logging.getLogger(__name__)
        self.enable_eef = enable_eef
        self.enable_scene_graph = enable_scene_graph
        self.gsam2_client = gsam2_client
        self.cotracker_client = cotracker_client
        self.object_mask_mode = str(getattr(
            config.detection, "object_mask_mode", "sam31_every_frame",
        ))
        if self.object_mask_mode not in {
            "keyframe_propagation", "sam31_every_frame",
        }:
            raise ValueError(
                f"unsupported object_mask_mode: {self.object_mask_mode}"
            )
        if (
            self.object_mask_mode == "sam31_every_frame"
            and str(config.services.segmentation_backend).lower() != "sam3.1"
        ):
            raise ValueError(
                "sam31_every_frame requires segmentation_backend=sam3.1"
            )

        self._is_droid_gt_pipeline = (
            str(config.dataset.name).strip().lower() == "droid"
        )

        # DROID has official GT depth and two fixed cam-to-base transforms. It
        # must never instantiate or call the monocular DA3 metric pipeline.
        self.pipeline = None
        if not self._is_droid_gt_pipeline:
            self.pipeline = SingleViewMetricPipeline(
                depth_client=depth_client,
                gsam2_client=gsam2_client,
                logger=self.logger,
                dataset_name=config.dataset.name,
                calibration_params=config.calibration,
            )
        self._droid_scene_graph_pipeline = None

        # Object identifier (LLM-based prompt generation)
        self.object_identifier = object_identifier

        # Scene graph builder
        self.scene_graph_builder = SceneGraphBuilder3D()

        # 3D scene builder (static / dynamic / interaction layers)
        self.scene_3d_builder = Scene3DBuilder(log=self.logger)

        # Data loader (lazy init)
        self._loader: Optional[UnifiedDatasetLoader] = None

        # DA3 lives on an independent production lane. One background worker
        # per episode worker overlaps exact depth inference with EEF/SAM3.1;
        # the shared GPU scheduler still owns batching and memory admission.
        self._depth_prefetch_executor = (
            None if self._is_droid_gt_pipeline else ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="episode-depth-prefetch",
            )
        )
        self._depth_prefetch_future = None

        # EEF tracker (lazy init; requires cotracker client). DROID already has
        # authoritative base-frame EEF state and never calls this image-space
        # tracker, so constructing it only adds startup work and dependencies.
        self._eef_tracker = None
        if self._is_droid_gt_pipeline:
            self.logger.info(
                "DROID uses GT EEF state; skipping legacy EEFTracker init"
            )
        else:
            try:
                from annotator.pipeline.calibration.eef_tracker import EEFTracker
                if self.cotracker_client is None:
                    from annotator.utils.cotracker_client import CoTrackerClient
                    self.cotracker_client = CoTrackerClient(
                        url=(
                            f"http://{config.services.cotracker_host}:"
                            f"{config.services.cotracker_port}"
                        ),
                    )
                self._eef_tracker = EEFTracker(
                    config=config.calibration,
                    gsam2_client=gsam2_client,
                    cotracker_client=self.cotracker_client,
                    logger=self.logger,
                )
                self.logger.info("EEFTracker initialized")
            except Exception as e:
                self.logger.warning(
                    f"EEFTracker init failed (2D EEF tracking disabled): {e}"
                )

    def _segmentation_provenance(self) -> Dict[str, Any]:
        """Separate formal object masks from auxiliary EEF routing.

        The resilient client may legitimately use Grounded-SAM2 to obtain an
        EEF reference when SAM3.1 returns an empty gripper detection. Formal
        object masks still call SAM3.1 primary-only on every frame, so a single
        aggregate ``last_backend`` field is otherwise misleading.
        """
        provenance = segmentation_backend_provenance(self.gsam2_client)
        if self.object_mask_mode == "sam31_every_frame":
            provenance["formal_object_masks"] = {
                "backend": "sam3.1",
                "frame_policy": "direct_every_frame",
                "routing": "primary_only",
                "fallback_used": False,
            }
            provenance["auxiliary_eef_may_use_fallback"] = True
        return provenance

    def _target_recovery_options(self) -> Dict[str, Any]:
        detection = self.config.detection
        return {
            "enabled": bool(getattr(
                detection, "target_recovery_enabled", True,
            )) and self.object_mask_mode == "sam31_every_frame",
            "aggregate_enabled": bool(getattr(
                detection, "target_recovery_aggregate_enabled", True,
            )),
            "max_frames": int(getattr(
                detection, "target_recovery_max_frames", 8,
            )),
            "max_seconds": float(getattr(
                detection, "target_recovery_max_seconds", 10.0,
            )),
            "box_threshold": float(getattr(
                detection, "target_recovery_box_threshold", 0.20,
            )),
            "text_threshold": float(getattr(
                detection, "target_recovery_text_threshold", 0.15,
            )),
            "minimum_direct_ratio": float(getattr(
                detection, "target_recovery_min_direct_ratio", 0.08,
            )),
            "minimum_track_score": float(getattr(
                detection, "target_recovery_min_track_score", 0.55,
            )),
            "minimum_margin": float(getattr(
                detection, "target_recovery_min_margin", 0.15,
            )),
            "batch_items": int(getattr(
                detection, "sam31_batch_items", 128,
            )),
        }

    @property
    def loader(self) -> UnifiedDatasetLoader:
        if self._loader is None:
            self._loader = UnifiedDatasetLoader.from_config(
                self.config, logger=self.logger
            )
        return self._loader

    @property
    def droid_scene_graph_pipeline(self):
        if not self._is_droid_gt_pipeline:
            raise RuntimeError(
                "DROID scene-graph pipeline requested for non-DROID data"
            )
        if self._droid_scene_graph_pipeline is None:
            from annotator.pipeline.droid_gt_scene_graph import (
                DROIDGTSceneGraphPipeline,
            )
            self._droid_scene_graph_pipeline = DROIDGTSceneGraphPipeline(
                self.config,
                self.gsam2_client,
                cotracker_client=self.cotracker_client,
                logger=self.logger,
            )
        return self._droid_scene_graph_pipeline

    def annotate(
        self,
        episode_idx: int,
        text_prompts: Optional[list] = None,
        camera_name: Optional[str] = None,
        test_frame_idx: Optional[int] = None,
        gpu_phase_complete_callback: Optional[Callable[[], None]] = None,
    ) -> Dict[str, Any]:
        """
        Annotate a single episode end-to-end.

        Args:
            episode_idx: Episode index to annotate.
            text_prompts: Object detection prompts. If None, uses ObjectIdentifier.
            camera_name: Camera to use (default: first camera in config).
            test_frame_idx: Frame index for metric estimation (default: middle).
            gpu_phase_complete_callback: Optional idempotent notification used
                by the batch runner to overlap this episode's CPU-only tail
                with the next episode's model work.

        Returns:
            Annotation result dict (JSON-serializable).
        """
        self.logger.info("=" * 70)
        self.logger.info(f"Annotating episode {episode_idx} ({self.config.dataset.name})")
        self.logger.info("=" * 70)
        episode_started_at = time.perf_counter()
        stage_started_at = episode_started_at
        stage_timings = {}
        gpu_phase_completed_at = None

        def finish_stage(name):
            nonlocal stage_started_at
            now = time.perf_counter()
            stage_timings[name] = round(now - stage_started_at, 4)
            stage_started_at = now

        def notify_gpu_phase_complete():
            nonlocal gpu_phase_completed_at
            if gpu_phase_completed_at is not None:
                return
            gpu_phase_completed_at = time.perf_counter()
            if gpu_phase_complete_callback is None:
                return
            try:
                gpu_phase_complete_callback()
            except Exception:
                # A scheduling hint must never invalidate an otherwise valid
                # annotation.  The runner's finally block owns the fallback
                # release if the callback itself cannot release its lease.
                self.logger.exception("GPU phase completion callback failed")
        # Depth is shared by calibration, metric reconstruction, and V3.  Join
        # a writer left by an aborted prior annotation before replacing its
        # episode-scoped cache, so frame indices can never leak or race.
        previous_depth_future = self._depth_prefetch_future
        if previous_depth_future is not None:
            try:
                previous_depth_future.result()
            except Exception:
                self.logger.debug(
                    "Prior DA3 prefetch ended with an error before cache reset",
                    exc_info=True,
                )
            self._depth_prefetch_future = None
        if self.pipeline is not None:
            self.pipeline.depth_corrector.clear_episode_cache()
        self._pending_mask_cache = None

        # --- Step 1: Load episode ---
        self.logger.info("Step 1: Loading episode data")
        try:
            episode = self.loader.load_episode(episode_idx)
        except Exception as exc:
            if not self._is_droid_gt_pipeline:
                raise
            from annotator.datasets.droid.gt_loader import DROIDPreflightRejected
            if not isinstance(exc, DROIDPreflightRejected):
                raise
            notify_gpu_phase_complete()
            reasons = list(exc.report.get("rejection_reasons") or (
                "droid_gt_preflight_rejected",
            ))
            graph = metric_scene_graph_rejection(
                n_frames=0,
                reasons=reasons,
                task_instruction=None,
                tracking_source="droid_gt_multiview_preflight",
                failure_stage=str(exc.report.get(
                    "stage", "runtime_gt_geometry_preflight",
                )),
                calibration_status="invalid",
                motion_policy={
                    "dataset": "droid",
                    "model_inference_started": False,
                },
                recovery_diagnostics={"failure_code": reasons[0]},
            )
            elapsed = round(time.perf_counter() - episode_started_at, 4)
            return {
                "success": False,
                "dataset": "droid",
                "episode_idx": int(episode_idx),
                "instruction": None,
                "n_frames": 0,
                "text_prompts": list(text_prompts or ()),
                "object_mask_mode": "sam31_every_frame",
                "metric_geometry_provider": "droid_gt_depth_multiview",
                "preflight": dict(exc.report),
                "filtering": {
                    "eligible": False,
                    "rejection_stage": exc.report.get("stage"),
                    "rejection_reasons": reasons,
                    "model_inference_started": False,
                },
                "scene_graph_v3": graph,
                "performance": {
                    "stage_seconds": {"load_and_preflight": elapsed},
                    "gpu_phase_seconds": 0.0,
                    "cpu_tail_seconds": 0.0,
                    "total_seconds": elapsed,
                    "preflight_rejected_before_gpu": True,
                    "da3_calls": 0,
                },
                "timestamp": datetime.now().isoformat(),
            }
        cam = camera_name or self.config.dataset.camera_names[0]
        images = episode.get_image_sequence(cam)
        if not images:
            raise ValueError(f"No images for camera '{cam}' in episode {episode_idx}")
        self.logger.info(f"  {len(images)} frames, camera={cam}")
        finish_stage("load_episode")

        if self._is_droid_gt_pipeline:
            if camera_name is not None:
                self.logger.info(
                    "DROID formal pipeline ignores --camera=%s and selects "
                    "the stronger of the two fixed metric views", camera_name,
                )
            result = self.droid_scene_graph_pipeline.annotate(
                episode,
                text_prompts=text_prompts,
                gpu_phase_complete_callback=gpu_phase_complete_callback,
            )
            performance = result.setdefault("performance", {})
            droid_stages = dict(performance.get("stage_seconds") or {})
            performance["stage_seconds"] = {
                "load_episode": stage_timings["load_episode"],
                **droid_stages,
            }
            performance["total_seconds"] = round(
                time.perf_counter() - episode_started_at, 4
            )
            performance["da3_calls"] = 0
            return result

        # Resolve the formal input contract before scheduling any model work.
        # Empty-language Bridge/Fractal episodes are intentionally excluded
        # from production, not guessed from motion after consuming GPUs.
        support_surface_name = None
        episode_objects_info = None
        dataset_name = str(episode.dataset_name).strip().lower()
        if dataset_name in {"bridge", "fractal"}:
            try:
                from annotator.utils.object_list import load_episode_objects
                episode_objects_info = load_episode_objects(
                    episode_idx,
                    dataset_name=dataset_name,
                )
                if episode_objects_info is not None:
                    support_surface_name = (
                        episode_objects_info.support_surface_name
                    )
                    if (
                        text_prompts is None
                        and episode_objects_info.graph_objects
                    ):
                        text_prompts = list(
                            episode_objects_info.graph_objects
                        )
            except Exception as exc:
                self.logger.info(
                    "Input contract: object_list unavailable (%s)", exc,
                )
        formal_metric_run = bool(
            self.enable_scene_graph
            and self.object_mask_mode == "sam31_every_frame"
            and dataset_name in {"bridge", "fractal"}
        )
        dataset_task_instruction = str(
            getattr(episode, "instruction", None) or ""
        ).strip()
        resolved_task_instruction = (
            (episode_objects_info.task_instruction or "").strip()
            if episode_objects_info is not None
            else ""
        ) or dataset_task_instruction
        listed_interaction_target = (
            episode_objects_info.interaction_object
            if episode_objects_info is not None else None
        )
        target_resolution_payload = {
            "dataset": dataset_name,
            "resolved_target": listed_interaction_target,
            "task_target": None,
            "object_list_target": listed_interaction_target,
            "grammar_family": None,
            "alias_compatible": True,
            "reason": "object_list_target",
        }
        resolved_interaction_target = listed_interaction_target
        if dataset_name == "fractal":
            target_resolution = resolve_fractal_interaction_target(
                resolved_task_instruction,
                listed_interaction_target,
            )
            resolved_interaction_target = target_resolution.resolved_target
            target_resolution_payload = {
                "dataset": dataset_name,
                "resolved_target": target_resolution.resolved_target,
                "task_target": target_resolution.task_target,
                "object_list_target": target_resolution.object_list_target,
                "grammar_family": target_resolution.grammar_family,
                "alias_compatible": target_resolution.alias_compatible,
                "reason": target_resolution.reason,
            }
            if (
                target_resolution.task_target
                and target_resolution.resolved_target
                == target_resolution.task_target
                and target_resolution.object_list_target
                != target_resolution.task_target
            ):
                # Keep every listed scene object, but query the authoritative
                # task target first.  The incompatible object-list value may
                # still be a real stationary object (for example a bowl), so
                # deleting it would make the scene graph less complete.
                prompt_values = [
                    target_resolution.task_target,
                    *(text_prompts or ()),
                ]
                text_prompts = list(dict.fromkeys(
                    value for value in prompt_values if str(value).strip()
                ))
                self.logger.info(
                    "Input contract: Fractal task grammar replaced "
                    "incompatible interaction target %r with %r",
                    target_resolution.object_list_target,
                    target_resolution.task_target,
                )
        input_failure = None
        if (
            formal_metric_run
            and dataset_name == "fractal"
            and not dataset_task_instruction
        ):
            # Fractal has authoritative language in LeRobot metadata. Do not
            # let an auxiliary object-list description manufacture eligibility
            # for the eight source episodes whose task string is empty.
            input_failure = "missing_task_instruction"
        elif formal_metric_run and not str(
            resolved_task_instruction or ""
        ).strip():
            input_failure = "missing_task_instruction"
        elif (
            formal_metric_run
            and dataset_name == "bridge"
            and not str(resolved_interaction_target or "").strip()
        ):
            input_failure = "missing_interaction_target"
        if input_failure is not None:
            validation = {
                "version": MANIPULATED_OBJECT_VALIDATION_VERSION,
                "status": "rejected",
                "requested_label": resolved_interaction_target,
                "selected_instance_ids": [],
                "reason": input_failure,
                "negative_flags": [input_failure],
                "candidates": [],
            }
            graph = metric_scene_graph_rejection(
                n_frames=len(images),
                reasons=[input_failure],
                task_instruction=resolved_task_instruction,
                tracking_source="input_contract",
                failure_stage="input_contract",
                motion_policy={
                    "dataset": episode.dataset_name,
                    "object_mask_mode": self.object_mask_mode,
                    "manipulated_object_validation": validation,
                    "input_target_resolution": target_resolution_payload,
                },
                recovery_diagnostics={"failure_code": input_failure},
            )
            notify_gpu_phase_complete()
            return {
                "success": False,
                "dataset": episode.dataset_name,
                "episode_idx": episode.episode_idx,
                "instruction": getattr(episode, "instruction", None),
                "camera": cam,
                "n_frames": len(images),
                "text_prompts": text_prompts or [],
                "object_mask_mode": self.object_mask_mode,
                "interaction_target_resolution": target_resolution_payload,
                "scene_graph_v3": graph,
                "timestamp": datetime.now().isoformat(),
                "performance": {
                    "stage_seconds": stage_timings,
                    "gpu_phase_seconds": round(
                        time.perf_counter() - episode_started_at, 4,
                    ),
                    "cpu_tail_seconds": 0.0,
                    "total_seconds": round(
                        time.perf_counter() - episode_started_at, 4,
                    ),
                    "input_contract_rejected_before_gpu": True,
                },
            }

        depth_prefetch_started_at = None
        if (
            self.pipeline.geometry_provider == "da3"
            and bool(getattr(
                self.config.services, "async_depth_prefetch", False,
            ))
        ):
            depth_prefetch_started_at = time.perf_counter()
            self._depth_prefetch_future = self._depth_prefetch_executor.submit(
                self.pipeline.depth_corrector.prefetch_depths,
                list(images),
                batch_size=4,
            )
            self.logger.info(
                "  DA3 prefetch queued early on its independent GPU lane"
            )

        # --- Step 2: EEF tracking (optional) ---
        eef_positions, eef_2d, eef_vis = None, None, None
        eef_masks = None
        eef_quaternions = None
        gripper_states = None
        if self.enable_eef and self.config.dataset.name in (
            "bridge", "droid", "fractal",
        ):
            self.logger.info("Step 2: EEF tracking")
            eef_positions = self._extract_eef_positions(episode)
            eef_quaternions = episode.get_eef_quaternions()
            gripper_states = self._extract_gripper_states(episode)
            if eef_positions is not None and len(eef_positions) != len(images):
                self.logger.warning(
                    "  EEF trajectory length mismatch: %d states vs %d images; disabling EEF",
                    len(eef_positions), len(images),
                )
                eef_positions = None
            if eef_quaternions is None:
                self.logger.warning("  EEF quaternions unavailable or invalid; good alignment disabled")
            elif len(eef_quaternions) != len(images):
                self.logger.warning(
                    "  EEF quaternion length mismatch: %d states vs %d images; good alignment disabled",
                    len(eef_quaternions), len(images),
                )
                eef_quaternions = None
            if gripper_states is not None and len(gripper_states) != len(images):
                self.logger.warning(
                    "  Gripper-state length mismatch: %d states vs %d images; motion gate disabled",
                    len(gripper_states), len(images),
                )
                gripper_states = None

            # 2D tracking via EEFTracker (for depth correction anchor)
            if eef_positions is not None and self._eef_tracker is not None:
                try:
                    images_np = [np.array(img) for img in images]
                    # Set dataset-specific prompt
                    eef_prompt = self.config.calibration.eef_prompts_by_dataset.get(
                        self.config.dataset.name,
                        self.config.calibration.eef_prompt,
                    )
                    self._eef_tracker.config.eef_prompt = eef_prompt
                    track_result = self._eef_tracker.track_camera(
                        cam, images_np, eef_positions=eef_positions,
                    )
                    eef_2d = track_result.points_2d
                    eef_vis = track_result.visibility
                    eef_masks = track_result.masks
                    self.logger.info(
                        f"  EEF 2D tracked: {int(eef_vis.sum())}/{len(eef_vis)} visible frames"
                    )
                except Exception as e:
                    self.logger.warning(f"  EEF 2D tracking failed: {e}")
        else:
            self.logger.info("Step 2: EEF tracking skipped")
        finish_stage("eef_tracking")

        # Whole-arm visibility evidence is deliberately separate from the EEF
        # masks above. The latter remain untouched for gripper CAD/depth
        # calibration; this track is consumed only by temporal occlusion logic.
        robot_occluder_track = None
        if (
            self.enable_scene_graph
            and episode.dataset_name in {"bridge", "fractal"}
            and bool(getattr(
                self.config.detection,
                "robot_occluder_tracking_enabled",
                True,
            ))
        ):
            try:
                robot_occluder_track = track_robot_occluder_masks(
                    self.logger,
                    self.gsam2_client,
                    images,
                    dataset_name=episode.dataset_name,
                    eef_masks=eef_masks,
                    initial_reference_count=int(getattr(
                        self.config.detection,
                        "robot_occluder_initial_references", 6,
                    )),
                    maximum_reference_count=int(getattr(
                        self.config.detection,
                        "robot_occluder_max_references", 10,
                    )),
                    minimum_coverage=float(getattr(
                        self.config.detection,
                        "robot_occluder_min_coverage", 0.80,
                    )),
                )
            except Exception as exc:
                self.logger.exception(
                    "  Whole-arm occluder tracking failed; using EEF-only "
                    "visibility evidence: %s", exc,
                )
                robot_occluder_track = RobotOccluderTrack(
                    masks=(
                        list(eef_masks)
                        if eef_masks is not None else [None] * len(images)
                    ),
                    scores=[0.0] * len(images),
                    source=(
                        "eef_fallback"
                        if eef_masks is not None else "unavailable"
                    ),
                    degraded=True,
                    diagnostics={"error": f"{type(exc).__name__}: {exc}"},
                )
        finish_stage("robot_occluder_tracking")

        # --- Step 3: Object identification ---
        if (
            episode_objects_info is None
            and text_prompts is None
            and dataset_name in {"bridge", "fractal"}
        ):
            # Prefer the dataset-specific object list and support surface, then
            # deterministic instruction parsing. The robot itself is tracked
            # separately as an occluder and is not an object graph node.
            try:
                from annotator.utils.object_list import load_episode_objects
                ep_objs = load_episode_objects(
                    episode_idx,
                    dataset_name=dataset_name,
                )
                if ep_objs is not None and ep_objs.graph_objects:
                    episode_objects_info = ep_objs
                    text_prompts = list(ep_objs.graph_objects)
                    support_surface_name = ep_objs.support_surface_name
                    self.logger.info(
                        f"Step 3: object_list objects={text_prompts}, "
                        f"support='{support_surface_name}'"
                    )
            except Exception as e:
                self.logger.info(f"Step 3: object_list unavailable ({e})")

        if text_prompts is None:
            inferred_prompts = infer_object_prompts_from_instruction(
                resolved_task_instruction,
            )
            if inferred_prompts:
                text_prompts = inferred_prompts
                self.logger.info(
                    "Step 3: instruction-rule objects=%s", text_prompts,
                )

        if text_prompts is None:
            if self.object_identifier is not None:
                self.logger.info("Step 3: LLM object identification")
                mid = len(images) // 2
                text_prompts = self.object_identifier.identify(images[mid])
                self.logger.info(f"  Identified: {text_prompts}")
            else:
                text_prompts = ["cup", "bowl", "plate"]
                self.logger.info(f"Step 3: Using default prompts: {text_prompts}")
        finish_stage("object_identification")

        # Build the canonical masks once and feed them to both the metric path
        # and V3.  Previously the metric pipeline grounded every prompt on
        # every frame, then V3 independently repeated four full-video SAM2
        # propagations.
        canonical_instances = None
        canonical_tracking_source = None
        canonical_references = None
        precomputed_segmentation = None
        calibration_gripper_masks = None
        temporal_analysis = None
        target_recovery_diagnostics = {}
        instance_queries = []
        requested_target_for_recovery = (
            resolved_interaction_target
        ) or (
            text_prompts[0]
            if text_prompts is not None and len(text_prompts) == 1 else None
        )
        if self.enable_scene_graph:
            canonical_references = resolve_reference_frames(
                len(images),
                (
                    episode_objects_info.frame_indices
                    if episode_objects_info is not None else None
                ),
            )
            instance_queries = list(dict.fromkeys(
                str(label).strip()
                for label in text_prompts
                if str(label).strip()
            ))
            if (
                support_surface_name
                and support_surface_name.lower()
                not in {label.lower() for label in instance_queries}
            ):
                instance_queries.append(support_surface_name)
            metric_queries = list(instance_queries)
            gripper_query = None
            if (
                self.pipeline.gripper_calibrator.enabled
                and (
                    self.object_mask_mode == "sam31_every_frame"
                    or (
                        eef_masks is None
                        and str(getattr(
                            self.config.calibration,
                            "metric_calibration_mode",
                            "off",
                        )) != "gripper_consensus"
                    )
                )
            ):
                gripper_query = self.pipeline.gripper_calibrator.prompt
                if gripper_query.lower() not in {
                    label.lower() for label in metric_queries
                }:
                    metric_queries.insert(0, gripper_query)
                if self.object_mask_mode == "sam31_every_frame":
                    # An explicit empty timeline means the dedicated query was
                    # attempted but found no gripper.  CAD calibration must not
                    # silently reuse the whole-arm EEF mask in that case.
                    calibration_gripper_masks = [None] * len(images)
            try:
                tracking_function = (
                    discover_and_track_instances_every_frame
                    if self.object_mask_mode == "sam31_every_frame"
                    else discover_and_track_instances
                )
                tracking_kwargs = {}
                if self.object_mask_mode == "sam31_every_frame":
                    tracking_kwargs["batch_items"] = int(getattr(
                        self.config.detection, "sam31_batch_items", 128,
                    ))
                    tracking_kwargs["retry_excluded_labels"] = (
                        [gripper_query] if gripper_query else []
                    )
                    tracking_kwargs["requested_label"] = (
                        requested_target_for_recovery
                    )
                    tracking_kwargs["task_instruction"] = (
                        resolved_task_instruction
                    )
                metric_instances, canonical_tracking_source = (
                    tracking_function(
                        self.logger,
                        self.gsam2_client,
                        images,
                        metric_queries,
                        canonical_references,
                        **tracking_kwargs,
                    )
                )
                gripper_instances = [
                    instance for instance in metric_instances
                    if gripper_query is not None
                    and instance.label.lower() == gripper_query.lower()
                ]
                if gripper_instances:
                    best_gripper = max(
                        gripper_instances,
                        key=lambda instance: (
                            sum(
                                mask is not None
                                and int(np.asarray(mask, dtype=bool).sum()) >= 50
                                for mask in instance.masks
                            ),
                            float(np.median([
                                score
                                for mask, score in zip(
                                    instance.masks, instance.scores,
                                )
                                if mask is not None
                            ] or [0.0])),
                        ),
                    )
                    calibration_gripper_masks = list(best_gripper.masks)
                    self.logger.info(
                        "  Dedicated CAD gripper masks: %d/%d direct frames",
                        sum(
                            mask is not None
                            and int(np.asarray(mask, dtype=bool).sum()) >= 50
                            for mask in calibration_gripper_masks
                        ),
                        len(images),
                    )
                canonical_instances = [
                    instance for instance in metric_instances
                    if gripper_query is None
                    or instance.label.lower() != gripper_query.lower()
                ]
                for display_index, instance in enumerate(
                    canonical_instances, start=1,
                ):
                    instance.display_index = display_index
                if canonical_instances or (
                    self.object_mask_mode == "sam31_every_frame"
                    and requested_target_for_recovery
                ):
                    temporal_started = time.perf_counter()
                    try:
                        temporal_analysis, target_recovery_diagnostics = (
                            build_temporal_analysis_with_target_recovery(
                            images=images,
                            instances=canonical_instances,
                            segmentation_client=self.gsam2_client,
                            cotracker_client=self.cotracker_client,
                            dataset_name=episode.dataset_name,
                            task_instruction=resolved_task_instruction,
                            requested_manipulated_object=(
                                requested_target_for_recovery
                            ),
                            eef_points_2d=eef_2d,
                            eef_masks=eef_masks,
                            robot_occluder_masks=(
                                robot_occluder_track.masks
                                if robot_occluder_track is not None else None
                            ),
                            robot_occluder_source=(
                                robot_occluder_track.source
                                if robot_occluder_track is not None else None
                            ),
                            gripper_states=gripper_states,
                            logger=self.logger,
                            recovery_options=self._target_recovery_options(),
                            )
                        )
                        if target_recovery_diagnostics.get("accepted"):
                            canonical_tracking_source = (
                                str(canonical_tracking_source)
                                + "+target_roi_recovery"
                            )
                        stage_timings["target_recovery_sam31"] = float(
                            target_recovery_diagnostics.get(
                                "elapsed_seconds", 0.0,
                            )
                        )
                        stage_timings["target_recovery_temporal"] = float(
                            target_recovery_diagnostics.get(
                                "temporal_rerun_seconds", 0.0,
                            )
                        )
                        temporal_analysis.motion_policy.update({
                            "object_mask_mode": self.object_mask_mode,
                            "input_target_resolution": (
                                target_resolution_payload
                            ),
                            "sam2_flow_gating": bool(
                                self.config.tracking.sam2_flow_gating
                            ),
                            "sam2_flow_refresh_gap": int(
                                self.config.tracking.sam2_flow_refresh_gap
                            ),
                        })
                    except Exception as exc:
                        # Temporal evidence is optional enrichment. Preserve
                        # canonical SAM2 masks and let V3 use its existing
                        # manipulated-object fallback if analysis itself fails.
                        temporal_analysis = None
                        self.logger.exception(
                            "  Temporal object analysis failed; retaining "
                            "canonical masks: %s", exc,
                        )
                    stage_timings["object_temporal_tracking"] = round(
                        time.perf_counter() - temporal_started, 4,
                    )
                if canonical_instances:
                    precomputed_segmentation = instances_to_segmentation_result(
                        canonical_instances,
                        frame_count=len(images),
                        camera_name=cam,
                        requested_labels=instance_queries,
                    )
                    if not precomputed_segmentation.tracks:
                        precomputed_segmentation = None
            except Exception as exc:
                self.logger.warning(
                    "  Canonical mask precomputation failed; legacy "
                    "segmentation fallback remains available: %s",
                    exc,
                )
                canonical_instances = None
        finish_stage("canonical_segmentation_tracking")

        # A formal metric graph can never become valid after the requested
        # object has exhausted SAM3.1 recovery and temporal/contact validation
        # still rejects it.  Running legacy per-prompt segmentation and metric
        # reconstruction after that point cannot change the target identity;
        # on a long Fractal episode it previously wasted 10--15 minutes (ep0)
        # before returning the same ``target_never_detected`` rejection.
        target_validation = (
            (getattr(temporal_analysis, "motion_policy", None) or {}).get(
                "manipulated_object_validation"
            )
            if temporal_analysis is not None else None
        ) or {}
        if (
            formal_metric_run
            and requested_target_for_recovery
            and target_validation.get("status") == "rejected"
        ):
            depth_prefetch_wait_started = time.perf_counter()
            if self._depth_prefetch_future is not None:
                try:
                    self._depth_prefetch_future.result()
                except Exception as exc:
                    self.logger.warning(
                        "  Early DA3 prefetch ended while target rejection "
                        "was finalized: %s", exc,
                    )
                finally:
                    self._depth_prefetch_future = None
            stage_timings["depth_prefetch_wait"] = round(
                time.perf_counter() - depth_prefetch_wait_started, 4,
            )
            stage_timings["metric_3d"] = 0.0
            reason = str(
                target_validation.get("reason")
                or target_recovery_diagnostics.get("failure_code")
                or "manipulated_object_validation_failed"
            )
            recovery_payload = dict(target_recovery_diagnostics)
            recovery_payload.setdefault("failure_code", reason)
            motion_policy = dict(temporal_analysis.motion_policy)
            for instance in canonical_instances or ():
                evidence = temporal_analysis.objects.get(
                    str(getattr(instance, "instance_id", ""))
                )
                if evidence is not None:
                    instance.temporal_states = list(evidence.temporal_states)
            graph = metric_scene_graph_rejection(
                n_frames=len(images),
                reasons=[
                    reason,
                    f"manipulated_object_validation_failed:{reason}",
                ],
                instances=canonical_instances or [],
                task_instruction=resolved_task_instruction,
                tracking_source=(
                    canonical_tracking_source or "sam31_every_frame"
                ),
                failure_stage="manipulated_object_validation",
                motion_policy=motion_policy,
                recovery_diagnostics=recovery_payload,
            )
            notify_gpu_phase_complete()
            self.logger.info(
                "  Early formal rejection before metric reconstruction: %s",
                reason,
            )
            return {
                "success": False,
                "dataset": episode.dataset_name,
                "episode_idx": episode.episode_idx,
                "instruction": getattr(episode, "instruction", None),
                "camera": cam,
                "n_frames": len(images),
                "text_prompts": list(text_prompts or ()),
                "object_mask_mode": self.object_mask_mode,
                "interaction_target_resolution": target_resolution_payload,
                "scene_graph_v3": graph,
                "timestamp": datetime.now().isoformat(),
                "performance": {
                    "stage_seconds": stage_timings,
                    "gpu_phase_seconds": round(
                        (gpu_phase_completed_at or time.perf_counter())
                        - episode_started_at,
                        4,
                    ),
                    "cpu_tail_seconds": 0.0,
                    "total_seconds": round(
                        time.perf_counter() - episode_started_at, 4,
                    ),
                    "early_target_rejection_before_metric": True,
                },
            }

        # --- Step 4: 3D metric estimation ---
        depth_prefetch_wait_started = time.perf_counter()
        if self._depth_prefetch_future is not None:
            try:
                self._depth_prefetch_future.result()
            except Exception as exc:
                # Completed chunks remain cached; ``pipeline.run`` performs the
                # existing exact fallback for any missing frame.
                self.logger.warning(
                    "  Early DA3 prefetch incomplete; Step 4 will retry "
                    "missing frames: %s", exc,
                )
            finally:
                self._depth_prefetch_future = None
        stage_timings["depth_prefetch_wait"] = round(
            time.perf_counter() - depth_prefetch_wait_started, 4,
        )
        if depth_prefetch_started_at is not None:
            stage_timings["depth_prefetch_elapsed"] = round(
                time.perf_counter() - depth_prefetch_started_at, 4,
            )
        self.logger.info("Step 4: Running SingleViewMetricPipeline")
        result: SingleViewMetricResult = self.pipeline.run(
            images=images,
            text_prompts=text_prompts,
            camera_name=cam,
            eef_positions=eef_positions,
            eef_quaternions=eef_quaternions,
            eef_2d_points=eef_2d,
            eef_visibility=eef_vis,
            eef_masks=eef_masks,
            gripper_cad_masks=calibration_gripper_masks,
            test_frame_idx=test_frame_idx,
            enable_depth_correction=(eef_positions is not None),
            gripper_states=gripper_states,
            support_surface_name=support_surface_name,
            precomputed_segmentation=precomputed_segmentation,
        )
        finish_stage("metric_3d")

        # Complete every remaining model request needed by Scene Graph V3
        # before entering the CPU-only builders below.  This creates a safe,
        # explicit hand-off point for the episode runner: later episodes may
        # start their GPU phase without changing the graph computation or
        # allowing model calls to escape the global scheduler.
        scene_graph_v3_preparation_error = None
        if self.enable_scene_graph:
            try:
                if canonical_instances is None:
                    tracking_function = (
                        discover_and_track_instances_every_frame
                        if self.object_mask_mode == "sam31_every_frame"
                        else discover_and_track_instances
                    )
                    tracking_kwargs = {}
                    if self.object_mask_mode == "sam31_every_frame":
                        tracking_kwargs["batch_items"] = int(getattr(
                            self.config.detection, "sam31_batch_items", 128,
                        ))
                        tracking_kwargs["retry_excluded_labels"] = []
                        tracking_kwargs["requested_label"] = (
                            requested_target_for_recovery
                        )
                    canonical_instances, canonical_tracking_source = (
                        tracking_function(
                            self.logger,
                            self.gsam2_client,
                            images,
                            instance_queries,
                            canonical_references,
                            **tracking_kwargs,
                        )
                    )
                    for display_index, instance in enumerate(
                        canonical_instances, start=1,
                    ):
                        instance.display_index = display_index
                if (
                    temporal_analysis is None
                    and (
                        canonical_instances
                        or (
                            self.object_mask_mode == "sam31_every_frame"
                            and requested_target_for_recovery
                        )
                    )
                ):
                    temporal_started = time.perf_counter()
                    try:
                        try:
                            temporal_analysis, target_recovery_diagnostics = (
                                build_temporal_analysis_with_target_recovery(
                                images=images,
                                instances=canonical_instances,
                                segmentation_client=self.gsam2_client,
                                cotracker_client=self.cotracker_client,
                                dataset_name=episode.dataset_name,
                                task_instruction=resolved_task_instruction,
                                requested_manipulated_object=(
                                    requested_target_for_recovery
                                ),
                                eef_points_2d=eef_2d,
                                eef_masks=eef_masks,
                                robot_occluder_masks=(
                                    robot_occluder_track.masks
                                    if robot_occluder_track is not None else None
                                ),
                                robot_occluder_source=(
                                    robot_occluder_track.source
                                    if robot_occluder_track is not None else None
                                ),
                                gripper_states=gripper_states,
                                logger=self.logger,
                                recovery_options=self._target_recovery_options(),
                                )
                            )
                            if target_recovery_diagnostics.get("accepted"):
                                canonical_tracking_source = (
                                    str(canonical_tracking_source)
                                    + "+target_roi_recovery"
                                )
                            stage_timings["target_recovery_sam31"] = float(
                                target_recovery_diagnostics.get(
                                    "elapsed_seconds", 0.0,
                                )
                            )
                            stage_timings["target_recovery_temporal"] = float(
                                target_recovery_diagnostics.get(
                                    "temporal_rerun_seconds", 0.0,
                                )
                            )
                            temporal_analysis.motion_policy.update({
                                "input_target_resolution": (
                                    target_resolution_payload
                                ),
                                "sam2_flow_gating": bool(
                                    self.config.tracking.sam2_flow_gating
                                ),
                                "sam2_flow_refresh_gap": int(
                                    self.config.tracking.sam2_flow_refresh_gap
                                ),
                            })
                        except Exception as exc:
                            temporal_analysis = None
                            self.logger.exception(
                                "  Temporal object analysis failed during "
                                "V3 preparation; retaining masks: %s", exc,
                            )
                    finally:
                        stage_timings["object_temporal_tracking"] = round(
                            time.perf_counter() - temporal_started, 4,
                        )
                if (
                    canonical_instances
                    and getattr(result, "alignment_3d", None) is not None
                    and getattr(result, "K", None) is not None
                ):
                    # The service advertises ``independent_single_view_exact``:
                    # one request carries four images, while the server still
                    # executes the original B=1 public API for every image.
                    # This removes transport/lock hand-off gaps without
                    # changing DA3's multi-view semantics or output values.
                    try:
                        self.pipeline.depth_corrector.prefetch_depths(
                            images,
                            batch_size=4,
                        )
                    except Exception as exc:
                        # Already completed chunks remain cached.  Missing
                        # frames transparently fall back to individual calls
                        # when V3 consumes them.
                        self.logger.warning(
                            "  Batched DA3 prefetch incomplete; using "
                            "per-frame fallback for misses: %s", exc,
                        )
            except Exception as exc:
                # Step 7 historically degrades to an explicit failed V3 graph
                # instead of failing the whole episode; retain that behavior.
                scene_graph_v3_preparation_error = exc
                self.logger.exception(
                    "  scene_graph_v3 GPU preparation failed: %s",
                    exc,
                )
        finish_stage("scene_graph_v3_gpu_preparation")
        notify_gpu_phase_complete()

        # --- Step 5: Scene graph ---
        scene_graph_data = None
        if self.enable_scene_graph and result.object_metrics:
            self.logger.info("Step 5: Building 3D scene graph")
            sg = self.scene_graph_builder.build_from_pipeline_result(result)
            scene_graph_data = sg.to_dict()
            scene_graph_data["deprecated"] = True
            scene_graph_data["replacement"] = "scene_graph_v3"
            quality_report = getattr(result, "calibration_quality", None)
            scene_graph_data["quality"] = {
                "calibration_status": (
                    quality_report.status.value if quality_report is not None else "invalid"
                ),
                "trusted": bool(quality_report is not None and quality_report.trusted),
                "approximate": bool(quality_report is None or quality_report.approximate),
                "source": (
                    "calibrated_alignment"
                    if getattr(result, "alignment_3d", None) is not None
                    else "camera_frame_fallback"
                ),
                "reasons": (
                    list(quality_report.reasons) if quality_report is not None
                    else ["calibration_unavailable"]
                ),
            }
            self.logger.info(f"  {len(sg.nodes)} objects, {len(sg.relations)} relations")
        else:
            self.logger.info("Step 5: Scene graph skipped (no metrics)")
        finish_stage("legacy_scene_graph")

        # --- Step 6: 3D scene layers (static + dynamic + interaction) ---
        static_3d_data, dynamic_3d_data, interaction_3d_data = None, None, None
        if result.object_metrics and eef_positions is not None:
            self.logger.info("Step 6: Building 3D scene layers")
            try:
                builder = self.scene_3d_builder

                # Resolve test_frame_idx
                _test_idx = test_frame_idx if test_frame_idx is not None else len(images) // 2

                # Use pipeline's K (dataset-specific focal length)
                _K = result.K

                # 优先用主管线产出的"好对齐"（CameraCalibrator + 支撑面 scale
                # 锚定，与 eval 同一配方）。无效/缺失时回退旧的 PnP cam→base。
                alignment_3d = getattr(result, 'alignment_3d', None)
                quality_report = getattr(result, "calibration_quality", None)
                quality_status = (
                    quality_report.status.value if quality_report is not None else "invalid"
                )
                # Weak calibration remains useful as explicitly approximate 3D;
                # invalid calibration falls back to the legacy PnP estimate.
                use_alignment = alignment_3d is not None and quality_status in ("ok", "weak")
                # cam → base (PnP with 2D-3D correspondences) — 作为回退/溯源对象
                cam_to_base = builder.estimate_cam_to_base(
                    camera_distance=result.camera_distance,
                    eef_positions=eef_positions,
                    eef_2d_points=eef_2d,
                    eef_visibility=eef_vis,
                    depth_corrected=result.depth_corrected,
                    K=_K,
                )
                if use_alignment:
                    self.logger.info(
                        f"  Using {quality_status} alignment "
                        f"(scale={alignment_3d.scale:.3f}, "
                        f"reproj_median={result.calib_reproj_median:.2f}px, "
                        f"approximate={quality_status != 'ok'})"
                    )
                    layer_source = "calibrated_alignment"
                else:
                    self.logger.info(
                        f"  Alignment invalid/missing — fallback to PnP cam→base "
                        f"(method={cam_to_base.method})"
                    )
                    alignment_3d = None
                    layer_source = f"pnp_fallback:{cam_to_base.method}"

                layer_quality = {
                    "calibration_status": quality_status,
                    "trusted": quality_status == "ok",
                    "approximate": quality_status != "ok",
                    "source": layer_source,
                    "reasons": (
                        list(quality_report.reasons) if quality_report is not None else
                        ["calibration_unavailable"]
                    ),
                }

                # static_3d
                static_3d = builder.build_static_3d(
                    object_metrics=result.object_metrics,
                    cam_to_base=cam_to_base,
                    test_frame_idx=_test_idx,
                    alignment_3d=alignment_3d,
                )
                static_3d_data = static_3d.to_dict()
                static_3d_data["deprecated"] = True
                static_3d_data["replacement"] = "scene_graph_v3"
                static_3d_data["quality"] = dict(layer_quality)

                # table_z_base for height reference
                table_z_base = 0.0
                if static_3d.table_plane_base is not None:
                    table_z_base = static_3d.table_plane_base['origin_base'][2]

                # dynamic_3d
                dynamic_3d = builder.build_dynamic_3d(
                    eef_positions=eef_positions,
                    gripper_states=gripper_states,
                    seg_result=result.segmentation,
                    images=images,
                    depth_corrected=result.depth_corrected,
                    K=_K,
                    cam_to_base=cam_to_base,
                    table_z_base=table_z_base,
                    subtasks=episode.metadata.get('subtasks') if hasattr(episode, 'metadata') and isinstance(getattr(episode, 'metadata', None), dict) else None,
                    object_metrics=result.object_metrics,
                    eef_semantics='eef_kin',
                    alignment_3d=alignment_3d,
                )
                dynamic_3d_data = dynamic_3d.to_dict()
                dynamic_3d_data["deprecated"] = True
                dynamic_3d_data["replacement"] = "scene_graph_v3"
                dynamic_3d_data["quality"] = dict(layer_quality)

                # interaction_3d
                interaction_3d = builder.build_interaction_3d(dynamic_3d, eef_positions)
                interaction_3d_data = interaction_3d.to_dict()
                interaction_3d_data["deprecated"] = True
                interaction_3d_data["replacement"] = "scene_graph_v3"
                interaction_3d_data["quality"] = dict(layer_quality)

                self.logger.info(
                    f"  static: {len(static_3d.objects)} objects, "
                    f"dynamic: {dynamic_3d.n_frames} frames, "
                    f"interaction: contact_frame={interaction_3d.contact_frame}"
                )
            except Exception as e:
                self.logger.warning(f"  3D scene layers failed: {e}")
        else:
            self.logger.info("Step 6: 3D scene layers skipped (no metrics or no EEF)")
        finish_stage("legacy_3d_layers")

        # --- Step 7: canonical instance-level spatiotemporal graph ---
        scene_graph_v3_data = None
        scene_graph_v3_failure_reasons = []
        if self.enable_scene_graph:
            self.logger.info("Step 7: Building instance-level scene_graph_v3")
            try:
                if scene_graph_v3_preparation_error is not None:
                    raise scene_graph_v3_preparation_error
                scene_graph_v3_data = self._build_scene_graph_v3(
                    images=images,
                    text_prompts=text_prompts,
                    camera_name=cam,
                    result=result,
                    eef_positions=eef_positions,
                    eef_quaternions=eef_quaternions,
                    gripper_states=gripper_states,
                    eef_masks=eef_masks,
                    robot_occluder_track=robot_occluder_track,
                    support_surface_name=support_surface_name,
                    interaction_object=resolved_interaction_target or (
                        text_prompts[0] if len(text_prompts) == 1 else None
                    ),
                    task_instruction=resolved_task_instruction,
                    reference_frame_indices=(
                        canonical_references
                    ),
                    tracked_instances=canonical_instances,
                    tracking_source=canonical_tracking_source,
                    temporal_analysis=temporal_analysis,
                )
                graph_violations = validate_scene_graph_v3(
                    scene_graph_v3_data,
                    expected_frames=len(images),
                    require_metric=True,
                    allow_rejection=True,
                )
                if graph_violations:
                    scene_graph_v3_failure_reasons = [
                        "scene_graph_contract:" + str(reason)
                        for reason in graph_violations
                    ]
                    raise ValueError(
                        "invalid scene_graph_v3: " + ",".join(graph_violations)
                    )
            except Exception as exc:
                self.logger.exception("  scene_graph_v3 failed: %s", exc)
                fallback_reasons = scene_graph_v3_failure_reasons or [
                    f"scene_graph_v3_failed:{type(exc).__name__}"
                ]
                alignment = getattr(result, "alignment_3d", None)
                calibration_status = getattr(
                    alignment, "quality_status", "unavailable",
                )
                quality_report = (
                    getattr(alignment, "quality_report", None) or {}
                )
                scene_graph_v3_data = metric_scene_graph_rejection(
                    n_frames=len(images),
                    reasons=fallback_reasons,
                    instances=canonical_instances or [],
                    task_instruction=resolved_task_instruction,
                    tracking_source=(
                        canonical_tracking_source or "unavailable"
                    ),
                    failure_stage="metric_scene_graph",
                    calibration_status=calibration_status,
                    calibration_confidence={
                        "ok": 1.0, "weak": 0.5, "invalid": 0.2,
                    }.get(calibration_status, 0.0),
                    calibration_reasons=(
                        quality_report.get("reasons") or ()
                    ),
                    motion_policy=(
                        getattr(temporal_analysis, "motion_policy", None)
                        or {}
                    ),
                    recovery_diagnostics=target_recovery_diagnostics,
                )
        finish_stage("scene_graph_v3")

        # --- Assemble output ---
        output = self._build_output(
            episode, cam, result, scene_graph_data, text_prompts,
            static_3d=static_3d_data,
            dynamic_3d=dynamic_3d_data,
            interaction_3d=interaction_3d_data,
            scene_graph_v3=scene_graph_v3_data,
        )
        if self._pending_mask_cache is not None:
            output["_mask_cache_payload"] = self._pending_mask_cache
        output["performance"] = {
            "stage_seconds": stage_timings,
            "gpu_phase_seconds": round(
                (gpu_phase_completed_at or time.perf_counter())
                - episode_started_at,
                4,
            ),
            "cpu_tail_seconds": round(
                time.perf_counter()
                - (gpu_phase_completed_at or episode_started_at),
                4,
            ),
            "total_seconds": round(
                time.perf_counter() - episode_started_at,
                4,
            ),
        }
        output["interaction_target_resolution"] = (
            target_resolution_payload
        )

        self.logger.info("=" * 70)
        self.logger.info(
            f"Done: {result.n_objects_with_metrics}/{result.n_objects_detected} "
            f"objects with metrics, scale_a={result.depth_scale_a:.3f}"
        )
        return output

    def _build_scene_graph_v3(
        self,
        *,
        images,
        text_prompts,
        camera_name,
        result,
        eef_positions,
        eef_quaternions,
        gripper_states,
        eef_masks,
        robot_occluder_track,
        support_surface_name,
        interaction_object,
        task_instruction,
        reference_frame_indices,
        tracked_instances=None,
        tracking_source=None,
        temporal_analysis=None,
    ) -> Dict[str, Any]:
        """Build the canonical multi-reference instance scene graph."""
        n_frames = len(images)
        references = resolve_reference_frames(
            n_frames, reference_frame_indices,
        )
        instance_queries = list(dict.fromkeys(
            str(label).strip()
            for label in text_prompts
            if str(label).strip()
        ))
        if (
            support_surface_name
            and support_surface_name.lower()
            not in {label.lower() for label in instance_queries}
        ):
            instance_queries.append(support_surface_name)
        instances = tracked_instances
        if instances is None:
            tracking_function = (
                discover_and_track_instances_every_frame
                if self.object_mask_mode == "sam31_every_frame"
                else discover_and_track_instances
            )
            tracking_kwargs = {}
            if self.object_mask_mode == "sam31_every_frame":
                tracking_kwargs["batch_items"] = int(getattr(
                    self.config.detection, "sam31_batch_items", 128,
                ))
                tracking_kwargs["retry_excluded_labels"] = []
                tracking_kwargs["requested_label"] = interaction_object
            instances, tracking_source = tracking_function(
                self.logger,
                self.gsam2_client,
                images,
                instance_queries,
                references,
                **tracking_kwargs,
            )
        elif tracking_source is None:
            tracking_source = "precomputed_multi_reference"
        if not instances:
            return metric_scene_graph_rejection(
                n_frames=n_frames,
                reasons=["no_object_instances"],
                task_instruction=task_instruction,
                tracking_source=tracking_source or "unavailable",
                failure_stage="object_segmentation",
                motion_policy=(
                    getattr(temporal_analysis, "motion_policy", None) or {}
                ),
            )
        robot_overlap_diagnostics = flag_robot_overlapping_instances(
            instances,
            (
                robot_occluder_track.masks
                if robot_occluder_track is not None else eef_masks
            ),
        )

        seed_idx = choose_instance_seed_frame(instances, references, n_frames)
        (
            _seed_objects,
            per_frame_masks,
            per_frame_scores,
            instance_labels,
            display_names,
        ) = instance_tracking_maps(instances, seed_idx)
        alignment = getattr(result, "alignment_3d", None)
        intrinsics = getattr(result, "K", None)
        if alignment is None or intrinsics is None:
            return metric_scene_graph_rejection(
                n_frames=n_frames,
                reasons=["calibration_unavailable"],
                instances=instances,
                task_instruction=task_instruction,
                tracking_source=tracking_source or "unknown",
                failure_stage="calibration",
                calibration_status="unavailable",
                motion_policy=(
                    getattr(temporal_analysis, "motion_policy", None) or {}
                ),
            )

        per_frame_depth = []
        for frame_idx, image in enumerate(images):
            depth_result = self.pipeline.depth_corrector.correct_depth(
                image,
                intrinsics,
                camera_name,
                return_intermediates=True,
                frame_idx=frame_idx,
            )
            per_frame_depth.append(
                depth_result.depth_metric
                if depth_result.depth_metric is not None
                else depth_result.depth_corrected
            )
        (
            per_frame_depth,
            temporal_depth_factors,
            depth_stabilization,
        ) = stabilize_temporal_depths(per_frame_depth)

        instance_ids = [instance.instance_id for instance in instances]
        graph = build_hybrid_scene_graph(
            labels=instance_ids,
            requested_manipulated_object=interaction_object,
            instance_labels=instance_labels,
            display_names=display_names,
            instance_identity={
                instance.instance_id: {
                    "confidence": instance.identity_confidence,
                    "semantic_confidence": instance.semantic_confidence,
                    "flags": instance.identity_flags,
                    "reference_frame_indices": (
                        instance.reference_frame_indices
                    ),
                    "first_visible_frame": instance.first_visible_frame,
                    "last_visible_frame": instance.last_visible_frame,
                    "display_index": instance.display_index,
                    "instance_kind": getattr(
                        instance, "instance_kind", "object",
                    ),
                    "aggregate_component_counts": list(getattr(
                        instance, "aggregate_component_counts", (),
                    )),
                    "recovery_diagnostics": dict(getattr(
                        instance, "recovery_diagnostics", {},
                    )),
                }
                for instance in instances
            },
            per_frame_masks=per_frame_masks,
            per_frame_mask_scores=per_frame_scores,
            per_frame_depth=per_frame_depth,
            intrinsics=intrinsics,
            alignment=alignment,
            seed_object_metrics={},
            eef_positions=eef_positions,
            eef_quaternions=eef_quaternions,
            gripper_states=gripper_states,
            support_surface_name=support_surface_name,
            task_instruction=task_instruction,
            expected_object_labels=instance_queries,
            tracking_source=tracking_source,
            reference_frame_indices=references,
            dynamic_full_geometry_frame_indices=sorted(set(
                [0, max(n_frames - 1, 0), seed_idx]
            )),
            max_full_geometry_references=1,
            temporal_analysis=temporal_analysis,
            dataset_name=self.config.dataset.name,
        )
        payload = graph.to_dict()
        payload.setdefault("motion_policy", {})["object_mask_mode"] = (
            self.object_mask_mode
        )
        payload.setdefault("annotation_policy", {})["object_mask_mode"] = (
            self.object_mask_mode
        )
        height, width = np.asarray(images[0]).shape[:2]
        mask_stack = np.zeros(
            (len(instance_ids), n_frames, height, width), dtype=bool,
        )
        valid_stack = np.zeros((len(instance_ids), n_frames), dtype=bool)
        score_stack = np.zeros(
            (len(instance_ids), n_frames), dtype=np.float32,
        )
        source_names = (
            "none", "sam_observed", "sam31_observed", "flow_reidentified",
            "flow_fused", "flow_predicted_visible",
            "flow_predicted_occluded", "flow_rejected",
        )
        source_to_code = {
            name: index for index, name in enumerate(source_names)
        }
        source_codes = np.zeros(
            (len(instance_ids), n_frames), dtype=np.uint8,
        )
        raw_mask_stack = np.zeros_like(mask_stack)
        raw_valid_stack = np.zeros_like(valid_stack)
        amodal_mask_stack = np.zeros_like(mask_stack)
        amodal_valid_stack = np.zeros_like(valid_stack)
        occlusion_fraction = np.full(
            (len(instance_ids), n_frames), np.nan, dtype=np.float32,
        )
        payload_instances = {
            str(item.get("instance_id")): item
            for item in payload.get("instances", ())
        }
        for label_index, instance_id in enumerate(instance_ids):
            tracked_instance = next(
                item for item in instances if item.instance_id == instance_id
            )
            masks = per_frame_masks.get(instance_id, ())
            scores = per_frame_scores.get(instance_id, ())
            node_payload = payload_instances.get(instance_id, {})
            states_by_frame = {
                int(state.get("frame_idx")): state
                for state in node_payload.get("temporal_states", ())
                if state.get("frame_idx") is not None
            }
            for frame_idx in range(n_frames):
                mask = masks[frame_idx] if frame_idx < len(masks) else None
                if mask is not None:
                    array = np.asarray(mask).astype(bool)
                    if array.shape == (height, width) and array.any():
                        mask_stack[label_index, frame_idx] = array
                        valid_stack[label_index, frame_idx] = True
                raw_mask = (
                    tracked_instance.raw_masks[frame_idx]
                    if frame_idx < len(tracked_instance.raw_masks) else None
                )
                if raw_mask is not None:
                    array = np.asarray(raw_mask).astype(bool)
                    if array.shape == (height, width) and array.any():
                        raw_mask_stack[label_index, frame_idx] = array
                        raw_valid_stack[label_index, frame_idx] = True
                amodal_mask = (
                    tracked_instance.amodal_masks[frame_idx]
                    if frame_idx < len(tracked_instance.amodal_masks) else None
                )
                if amodal_mask is not None:
                    array = np.asarray(amodal_mask).astype(bool)
                    if array.shape == (height, width) and array.any():
                        amodal_mask_stack[label_index, frame_idx] = array
                        amodal_valid_stack[label_index, frame_idx] = True
                if frame_idx < len(scores):
                    score_stack[label_index, frame_idx] = float(scores[frame_idx])
                state = states_by_frame.get(frame_idx)
                if state is not None:
                    source = str(state.get("mask_source") or "none")
                    source_codes[label_index, frame_idx] = source_to_code.get(
                        source, 0,
                    )
                    state["mask_key"] = (
                        f"{instance_id}:{frame_idx}"
                        if valid_stack[label_index, frame_idx] else None
                    )
                    value = state.get("occlusion_fraction")
                    if value is not None and np.isfinite(value):
                        occlusion_fraction[label_index, frame_idx] = float(value)
        robot_mask_stack = np.zeros((n_frames, height, width), dtype=bool)
        robot_valid_stack = np.zeros(n_frames, dtype=bool)
        if robot_occluder_track is not None:
            for frame_idx, mask in enumerate(robot_occluder_track.masks[:n_frames]):
                if mask is None:
                    continue
                array = np.asarray(mask).astype(bool)
                if array.shape == (height, width) and array.any():
                    robot_mask_stack[frame_idx] = array
                    robot_valid_stack[frame_idx] = True
        self._pending_mask_cache = {
            "labels": np.asarray(instance_ids, dtype=str),
            "masks": mask_stack,
            "valid": valid_stack,
            "scores": score_stack,
            "mask_source_names": np.asarray(source_names, dtype=str),
            "mask_source_codes": source_codes,
            "raw_masks": raw_mask_stack,
            "raw_valid": raw_valid_stack,
            "amodal_masks": amodal_mask_stack,
            "amodal_valid": amodal_valid_stack,
            "occlusion_fraction": occlusion_fraction,
            "robot_occluder_masks": robot_mask_stack,
            "robot_occluder_valid": robot_valid_stack,
        }
        calibration = payload.setdefault("calibration", {})
        calibration_status = str(
            getattr(alignment, "quality_status", "unknown")
        )
        quality_report = dict(
            getattr(alignment, "quality_report", None) or {}
        )
        calibration.update({
            "success": calibration_status in {"ok", "weak"},
            "publishable": calibration_status in {"ok", "weak"},
            "trusted": calibration_status == "ok",
            "status": calibration_status,
            "confidence": {
                "ok": 1.0, "weak": 0.5, "invalid": 0.2,
            }.get(calibration_status, 0.0),
            "reasons": list(quality_report.get("reasons") or ()),
            "robot_cad": (
                result.metric_calibration.robot_cad
                if getattr(result, "metric_calibration", None) is not None
                else None
            ),
        })
        payload["provenance"] = {
            "camera": camera_name,
            "tracking_source": tracking_source,
            "reference_frame_indices": references,
            "seed_frame_idx": int(seed_idx),
            "calibration_status": getattr(alignment, "quality_status", "unknown"),
            "robot_overlap_diagnostics": robot_overlap_diagnostics,
            "robot_occluder": (
                {
                    "source": robot_occluder_track.source,
                    "reference_frame_indices": list(
                        robot_occluder_track.reference_frame_indices
                    ),
                    "coverage": round(robot_occluder_track.coverage, 4),
                    "eef_containment": round(
                        robot_occluder_track.eef_containment, 4,
                    ),
                    "degraded": bool(robot_occluder_track.degraded),
                    "diagnostics": dict(robot_occluder_track.diagnostics),
                }
                if robot_occluder_track is not None else None
            ),
            "metric_calibration": (
                result.metric_calibration.to_dict()
                if getattr(result, "metric_calibration", None) is not None
                else None
            ),
            "segmentation_backend": self._segmentation_provenance(),
            "object_mask_mode": self.object_mask_mode,
            "depth_temporal_stabilization": depth_stabilization,
            "depth_temporal_scale_factors": [
                round(float(value), 6) for value in temporal_depth_factors
            ],
        }
        return payload

    def _extract_eef_positions(self, episode: EpisodeData) -> Optional[np.ndarray]:
        """Extract EEF positions from episode frames."""
        trajectory = episode.get_eef_trajectory()
        if trajectory is None:
            self.logger.warning("  EEF positions unavailable, incomplete, or invalid")
            return None
        return trajectory

    def _extract_gripper_states(self, episode: EpisodeData) -> Optional[np.ndarray]:
        """Extract canonical open fractions for geometry and motion code."""
        states = episode.get_gripper_open_fractions()
        if states is None:
            self.logger.warning("  Gripper states unavailable, incomplete, or invalid")
        return states

    def _build_output(
        self,
        episode: EpisodeData,
        camera_name: str,
        result: SingleViewMetricResult,
        scene_graph_data: Optional[Dict],
        text_prompts: list,
        static_3d: Optional[Dict] = None,
        dynamic_3d: Optional[Dict] = None,
        interaction_3d: Optional[Dict] = None,
        scene_graph_v3: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Build JSON-serializable output dict."""
        objects = {}
        for label, m in result.object_metrics.items():
            objects[label] = {
                "center_world": m.center.tolist(),
                "length_m": float(m.length),
                "width_m": float(m.width),
                "height_m": float(m.height),
                "visible_extent_m": (
                    [float(v) for v in m.visible_extent.tolist()]
                    if m.visible_extent is not None else None
                ),
                "full_extent_source": m.full_extent_source,
                "support_type": m.support_type,
                "shape_family": m.shape_family,
                "consistency_2d3d": float(m.consistency_2d3d),
                "shape_fit_iou": float(m.shape_fit_iou),
                "shape_fit_residual": float(m.shape_fit_residual),
                "quality_flags": sorted(m.quality_flags),
                "confidence": float(m.confidence),
            }

        alignment_info = None
        calibration_quality = (
            result.calibration_quality.to_dict()
            if getattr(result, "calibration_quality", None) is not None
            else None
        )
        metric_calibration = (
            result.metric_calibration.to_dict()
            if getattr(result, "metric_calibration", None) is not None
            else None
        )
        segmentation_backend = self._segmentation_provenance()
        canonical_gripper = episode.get_canonical_gripper_state()
        robot_state = None
        if canonical_gripper is not None:
            robot_state = {
                **canonical_gripper.provenance(),
                "raw_gripper_state": canonical_gripper.raw.tolist(),
                "open_fraction": canonical_gripper.open_fraction.tolist(),
                "closed_fraction": canonical_gripper.closed_fraction.tolist(),
            }
        if isinstance(scene_graph_v3, dict):
            graph_provenance = scene_graph_v3.setdefault("provenance", {})
            graph_provenance["metric_calibration"] = metric_calibration
            graph_provenance["segmentation_backend"] = segmentation_backend
        if getattr(result, 'alignment_3d', None) is not None:
            a = result.alignment_3d
            alignment_info = {
                "R_cb": a.R_cb.tolist(),
                "t_cb": a.t_cb.tolist(),
                "scale": float(a.scale),
                "depth_bias_m": float(getattr(a, "depth_bias", 0.0)),
                "calibration_valid": bool(result.calibration_valid),
                "quality_status": a.quality_status,
                "approximate": bool(a.approximate),
                "fallback_source": a.fallback_source,
                "reproj_median_px": float(result.calib_reproj_median),
                "reproj_95p_px": float(result.calib_reproj_95p),
                "support_scale_info": result.support_scale_info,
                "metric_calibration": metric_calibration,
                "quality_report": a.quality_report,
            }

        return {
            "success": bool(
                isinstance(scene_graph_v3, dict)
                and scene_graph_v3.get("success") is True
            ),
            "dataset": episode.dataset_name,
            "episode_idx": episode.episode_idx,
            "instruction": episode.instruction,
            "camera": camera_name,
            "n_frames": len(episode.frames),
            "text_prompts": text_prompts,
            "depth_scale_a": float(result.depth_scale_a),
            "gripper_scale_factor": float(result.gripper_scale_factor),
            "has_depth_correction": result.has_depth_correction,
            "calibration_quality": calibration_quality,
            "metric_calibration": metric_calibration,
            "segmentation_backend": segmentation_backend,
            "object_mask_mode": self.object_mask_mode,
            "robot_state": robot_state,
            "instruction_source": episode.metadata.get(
                "instruction_source", "dataset"
            ),
            "alignment_3d": alignment_info,
            "objects": objects,
            "scene_graph": scene_graph_data,
            "scene_graph_v3": scene_graph_v3,
            "static_3d": static_3d,
            "dynamic_3d": dynamic_3d,
            "interaction_3d": interaction_3d,
            "timestamp": datetime.now().isoformat(),
        }


def save_result(result: Dict, output_dir: Path, episode_idx: int):
    """Atomically save a standards-compliant annotation and optional masks."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"episode_{episode_idx:06d}_annotation.json"
    serializable_result = dict(result)
    mask_cache = serializable_result.pop("_mask_cache_payload", None)
    if mask_cache is not None:
        cache_name = f"episode_{episode_idx:06d}_hybrid_scene_graph_masks.npz"
        cache_path = output_dir / cache_name
        cache_metadata = {
            "file": cache_name,
            "format": "npz",
            "key_format": "{instance_id}:{frame_idx}",
            "labels": mask_cache["labels"].tolist(),
        }
        serializable_result["mask_cache"] = cache_metadata
        graph = serializable_result.get("scene_graph_v3")
        if isinstance(graph, dict):
            graph.setdefault("provenance", {})["mask_cache"] = cache_metadata
    quality = serializable_result.get("calibration_quality")
    # Encode before writing either sidecar. Python's default JSON encoder emits
    # NaN/Infinity, which is not valid RFC JSON and breaks strict downstream
    # parsers. Failing before the NPZ write also prevents an orphan mask cache
    # from making a rejected episode look publishable.
    annotation_text = json.dumps(
        serializable_result,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    quality_text = (
        json.dumps(quality, indent=2, ensure_ascii=False, allow_nan=False)
        if quality is not None else None
    )
    if mask_cache is not None:
        temporary_cache = cache_path.with_suffix(cache_path.suffix + ".tmp")
        with open(temporary_cache, "wb") as stream:
            np.savez_compressed(stream, **mask_cache)
        temporary_cache.replace(cache_path)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(annotation_text)
    temporary_path.replace(path)
    if quality is not None:
        quality_path = output_dir / f"episode_{episode_idx:06d}_calibration_quality.json"
        temporary_quality = quality_path.with_suffix(
            quality_path.suffix + ".tmp"
        )
        temporary_quality.write_text(quality_text)
        temporary_quality.replace(quality_path)
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Annotate a single episode with 3D metrics and scene graph"
    )
    parser.add_argument("--dataset", type=str, default="bridge",
                        choices=["bridge", "fractal", "droid"])
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--camera", type=str, default=None)
    parser.add_argument("--objects", nargs="+", default=None,
                        help="Object prompts (e.g. cup bowl)")
    parser.add_argument("--frame", type=int, default=None,
                        help="Test frame index for metric estimation")
    parser.add_argument("--no-eef", action="store_true",
                        help="Disable EEF tracking")
    parser.add_argument(
        "--grounded-sam2-socket", type=str, default=None,
        help="Override the Grounded-SAM2 Unix socket for this run",
    )
    parser.add_argument(
        "--segmentation-backend",
        choices=("grounded_sam2", "sam3", "sam3.1"),
        default="sam3.1",
    )
    parser.add_argument(
        "--object-mask-mode",
        choices=("keyframe_propagation", "sam31_every_frame"),
        default="sam31_every_frame",
    )
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    # Setup
    log = setup_logger(__file__)
    config = get_default_config(args.dataset)
    config.services.segmentation_backend = args.segmentation_backend
    config.detection.object_mask_mode = args.object_mask_mode
    if (
        args.object_mask_mode == "sam31_every_frame"
        and args.segmentation_backend != "sam3.1"
    ):
        parser.error("sam31_every_frame requires --segmentation-backend sam3.1")
    if args.grounded_sam2_socket:
        config.services.grounded_sam2_socket = args.grounded_sam2_socket

    # Output dir
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M")
        output_dir = SPAVLA_OUTPUT_ROOT / "0_useful" / f"{ts}_{args.dataset}_annotate"

    # Service clients
    depth_client = DepthClient(
        host=config.services.depth_host,
        port=config.services.depth_port,
    )
    gsam2_client = build_segmentation_client(
        config.services,
        backend=args.segmentation_backend,
        logger=log,
    )

    # LLM object identifier (optional)
    identifier = None
    if args.objects is None:
        try:
            from annotator.utils.llm_client import LLMClient
            llm = LLMClient(
                host=config.services.llm_host,
                port=config.services.llm_port,
            )
            identifier = ObjectIdentifier(llm_client=llm)
        except Exception as e:
            log.warning(f"LLM client unavailable, using default prompts: {e}")

    # Run
    annotator = EpisodeAnnotator(
        config=config,
        depth_client=depth_client,
        gsam2_client=gsam2_client,
        object_identifier=identifier,
        enable_eef=not args.no_eef,
        logger=log,
    )

    result = annotator.annotate(
        episode_idx=args.episode,
        text_prompts=args.objects,
        camera_name=args.camera,
        test_frame_idx=args.frame,
    )

    # Save
    path = save_result(result, output_dir, args.episode)
    log.info(f"Result saved to: {path}")


if __name__ == "__main__":
    main()
