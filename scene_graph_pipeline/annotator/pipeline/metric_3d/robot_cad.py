"""Compact, runtime-safe robot gripper CAD profiles.

The production workers do not depend on a neighbouring SimplerEnv checkout.
Profiles below are derived from its pinned URDF/meshes and retain enough
kinematic/provenance information for state-conditioned metric scale checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class RobotCADProfile:
    dataset: str
    robot_model: str
    gripper_state_semantics: str
    source_revision: str
    urdf_sha256: str
    urdf_path: str
    license: str
    # Expected gripper-frame AABB knots indexed by closed fraction.
    closedness_knots: Tuple[float, ...]
    extent_knots_m: Tuple[Tuple[float, float, float], ...]
    # Axes backed by a fixed CAD component and safe for point estimates.
    stable_axis_weights: Tuple[float, float, float]
    tcp_from_gripper_xyz_m: Tuple[float, float, float]
    tcp_from_gripper_rpy_rad: Tuple[float, float, float]
    crop_radius_m: float
    profile_version: str = "robot_cad_v1"
    asset_parameters: Tuple[Tuple[str, float], ...] = ()
    asset_hashes: Tuple[Tuple[str, str], ...] = ()

    def expected_extents_m(
        self,
        *,
        open_fraction: Optional[float] = None,
        closed_fraction: Optional[float] = None,
    ) -> np.ndarray:
        if closed_fraction is None:
            closed_fraction = (
                1.0 - float(open_fraction)
                if open_fraction is not None else 0.5
            )
        closed = float(np.clip(closed_fraction, 0.0, 1.0))
        knots = np.asarray(self.closedness_knots, dtype=np.float64)
        values = np.asarray(self.extent_knots_m, dtype=np.float64)
        return np.asarray([
            np.interp(closed, knots, values[:, axis])
            for axis in range(3)
        ], dtype=np.float64)

    def provenance(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "robot_model": self.robot_model,
            "profile_version": self.profile_version,
            "gripper_state_semantics": self.gripper_state_semantics,
            "source_revision": self.source_revision,
            "urdf_sha256": self.urdf_sha256,
            "urdf_path": self.urdf_path,
            "license": self.license,
            "runtime_external_dependency": False,
            "closedness_knots": list(self.closedness_knots),
            "extent_knots_m": [list(value) for value in self.extent_knots_m],
            "stable_axis_weights": list(self.stable_axis_weights),
            "tcp_from_gripper_xyz_m": list(self.tcp_from_gripper_xyz_m),
            "tcp_from_gripper_rpy_rad": list(
                self.tcp_from_gripper_rpy_rad
            ),
            "asset_parameters": dict(self.asset_parameters),
            "asset_hashes": dict(self.asset_hashes),
        }

    def asset_parameter(self, name: str) -> float:
        values = dict(self.asset_parameters)
        if name not in values:
            raise KeyError(f"CAD asset parameter {name!r} is not defined")
        return float(values[name])


_SOURCE_REVISION = "91d154bfd864577f8d2e80f3fc2f8b4d9df9ae5c"


ROBOT_CAD_PROFILES: Dict[str, RobotCADProfile] = {
    "bridge": RobotCADProfile(
        dataset="bridge",
        robot_model="WidowX 250",
        gripper_state_semantics="open_fraction",
        source_revision=_SOURCE_REVISION,
        urdf_sha256=(
            "5d0698c91b6be084439028f8f979a6e5473d2b08ef3fc3db5773b34c025a1d54"
        ),
        urdf_path=(
            "mani_skill2_real2sim/assets/descriptions/widowx_description/"
            "wx250s.urdf"
        ),
        license="MIT",
        closedness_knots=(0.0, 1.0),
        # The 104.569 mm crossbar is fixed. Other dimensions are conservative
        # visible-envelope priors and are not used as primary scale axes.
        extent_knots_m=(
            (0.096, 0.104569, 0.050358),
            (0.096, 0.104569, 0.050358),
        ),
        stable_axis_weights=(0.0, 1.0, 0.0),
        tcp_from_gripper_xyz_m=(0.075575, 0.0, 0.0),
        tcp_from_gripper_rpy_rad=(0.0, 0.0, 0.0),
        crop_radius_m=0.085,
    ),
    "fractal": RobotCADProfile(
        dataset="fractal",
        robot_model="Google Robot",
        gripper_state_semantics="closed_fraction",
        source_revision=_SOURCE_REVISION,
        urdf_sha256=(
            "caa6bc69c431e451c697227f4bf47ef257fdd3bab670f7db1e1d4d8b5621fb80"
        ),
        urdf_path=(
            "mani_skill2_real2sim/assets/descriptions/"
            "googlerobot_description/"
            "google_robot_meta_sim_fix_wheel_fix_fingertip.urdf"
        ),
        license="MIT",
        closedness_knots=(0.0, 0.25, 0.5, 0.75, 1.0),
        # Mesh-derived kinematic gripper envelopes in link_gripper axes.
        extent_knots_m=(
            (0.081056, 0.21768, 0.13074),
            (0.081056, 0.16799, 0.15357),
            (0.081056, 0.12085, 0.16630),
            (0.081056, 0.09809, 0.16761),
            (0.081056, 0.09809, 0.15735),
        ),
        # Palm x extent is articulation invariant; jaw-span axes are retained
        # as censored bounds only because a single view often sees one finger.
        stable_axis_weights=(1.0, 0.0, 0.0),
        tcp_from_gripper_xyz_m=(0.0043374896, 0.0018852949, 0.16353297),
        tcp_from_gripper_rpy_rad=(
            -0.001328879239766479,
            -0.00443973089771006,
            -0.0008686511567993004,
        ),
        crop_radius_m=0.13,
    ),
    "droid": RobotCADProfile(
        dataset="droid",
        robot_model="Franka Emika Panda Hand",
        gripper_state_semantics=(
            "raw_closed_fraction; canonical_open_fraction"
        ),
        source_revision="bfb375f6dab5471a281c9eff29015def5043127e",
        urdf_sha256=(
            "c8473bed49742da76b48233ccd696e24b593c9d0473a90d9f4470c41b7a4ee8b"
        ),
        urdf_path=(
            "EO1/experiments/7_franka/deoxys_control/deoxys/deoxys/"
            "franka_interface/robot_models/panda/panda_gripper.urdf"
        ),
        license="Apache-2.0",
        closedness_knots=(0.0, 1.0),
        # Union of the pinned visual hand/finger meshes in panda_hand axes.
        # The palm dominates the opening axis, so the full-mesh AABB is
        # articulation invariant even though the finger joint still moves.
        extent_knots_m=(
            (0.063045, 0.204516, 0.138246),
            (0.063045, 0.204516, 0.138246),
        ),
        # The 63.045 mm palm thickness is the least self-occluded fixed axis.
        stable_axis_weights=(1.0, 0.0, 0.0),
        # DROID records ``observation.state`` at the gripper frame, whereas
        # interaction/contact labels use the fingertip grasp TCP.  The latter
        # is nominally 15 cm along local +z.  Keep the 103.4 mm Panda hand
        # mounting transform separately below; it is not the grasp point.
        tcp_from_gripper_xyz_m=(0.0, 0.0, 0.15),
        tcp_from_gripper_rpy_rad=(0.0, 0.0, 0.0),
        crop_radius_m=0.13,
        profile_version="droid_franka_hand_cad_v2",
        asset_parameters=(
            ("panda_hand_mount_offset_m", 0.1034),
            ("urdf_grasp_target_offset_m", 0.105),
            ("finger_root_offset_m", 0.0584),
            ("maximum_finger_travel_m", 0.0400),
            ("compact_palm_half_width_m", 0.0400),
            ("compact_palm_half_thickness_m", 0.0320),
            ("compact_finger_half_thickness_m", 0.0180),
        ),
        asset_hashes=(
            (
                "visual_hand_obj_sha256",
                "3c95c6f99024842a8b9e73629dacc30ac5ee459feb0dbcc16df765fd27620584",
            ),
            (
                "visual_finger_obj_sha256",
                "c6959401c281e6d5b4486f08072140b6fdb3461678face301ac448cec06322d3",
            ),
            (
                "collision_hand_obj_sha256",
                "a216bedc742a736f2c6cab010c6014475fe5f7b5ed53e371509adf885df618a2",
            ),
            (
                "collision_finger_obj_sha256",
                "c05dee2e2770ac3d45a097cec4a9d758e279ebdb7dc550eb249571c4690a6476",
            ),
        ),
    ),
}


def get_robot_cad_profile(dataset_name: Optional[str]) -> Optional[RobotCADProfile]:
    if not dataset_name:
        return None
    return ROBOT_CAD_PROFILES.get(str(dataset_name).strip().lower())


def robot_cad_provenance(dataset_name: Optional[str]) -> Optional[Dict[str, Any]]:
    profile = get_robot_cad_profile(dataset_name)
    return profile.provenance() if profile is not None else None
