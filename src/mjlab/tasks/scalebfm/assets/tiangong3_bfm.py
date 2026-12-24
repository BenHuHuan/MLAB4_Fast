"""Tiangong 3 (29-DOF, head-fixed) robot asset and actuator config for ScaleBFM on MLAB4_Fast."""

from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg
from mjlab.utils.tiangong_capsule_collision import Tiangong3CapsuleCollisionCfg

DEFAULT_TIANGONG3_XML = Path(
  os.environ.get(
    "TIANGONG3_BFM_XML",
    "/data/HUAN/scalebfm_tiangong3/assets/tiangong3_29dof/model29/sdk_a_scene.xml",
  )
)
TIANGONG3_29DOF_XML: Path = DEFAULT_TIANGONG3_XML

# Exact 29-DOF joint order matching Retarget_X (configs/robots/tiangong3.yaml) & sdk_a_scene.xml
TIANGONG3_29DOF_JOINT_NAMES: tuple[str, ...] = (
  "hip_pitch_l_joint",
  "hip_roll_l_joint",
  "hip_yaw_l_joint",
  "knee_pitch_l_joint",
  "ankle_pitch_l_joint",
  "ankle_roll_l_joint",
  "hip_pitch_r_joint",
  "hip_roll_r_joint",
  "hip_yaw_r_joint",
  "knee_pitch_r_joint",
  "ankle_pitch_r_joint",
  "ankle_roll_r_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "shoulder_pitch_l_joint",
  "shoulder_roll_l_joint",
  "shoulder_yaw_l_joint",
  "elbow_pitch_l_joint",
  "elbow_yaw_l_joint",
  "wrist_pitch_l_joint",
  "wrist_roll_l_joint",
  "shoulder_pitch_r_joint",
  "shoulder_roll_r_joint",
  "shoulder_yaw_r_joint",
  "elbow_pitch_r_joint",
  "elbow_yaw_r_joint",
  "wrist_pitch_r_joint",
  "wrist_roll_r_joint",
)

# 14 ScaleBFM tracking keypoints mapped 1:1 from Unitree G1 to Tiangong 3
TIANGONG3_29DOF_BODY_NAMES: tuple[str, ...] = (
  "pelvis",
  "hip_roll_l_link",
  "knee_pitch_l_link",
  "ankle_roll_l_link",
  "hip_roll_r_link",
  "knee_pitch_r_link",
  "ankle_roll_r_link",
  "waist_pitch_link",
  "shoulder_roll_l_link",
  "elbow_pitch_l_link",
  "wrist_roll_l_link",
  "shoulder_roll_r_link",
  "elbow_pitch_r_link",
  "wrist_roll_r_link",
)

# 8 ScaleBFM sparse-to-dense control modes
TIANGONG3_29DOF_MODE_CANDIDATES: dict[str, tuple[str, ...]] = {
  "Pelvis-1": ("pelvis",),
  "UMI-2": ("wrist_roll_l_link", "wrist_roll_r_link"),
  "VR-3": ("pelvis", "wrist_roll_l_link", "wrist_roll_r_link"),
  "UMI-4": (
    "wrist_roll_l_link",
    "wrist_roll_r_link",
    "ankle_roll_l_link",
    "ankle_roll_r_link",
  ),
  "VR-5": (
    "pelvis",
    "wrist_roll_l_link",
    "wrist_roll_r_link",
    "ankle_roll_l_link",
    "ankle_roll_r_link",
  ),
  "UpperBody-6": (
    "shoulder_roll_l_link",
    "elbow_pitch_l_link",
    "wrist_roll_l_link",
    "shoulder_roll_r_link",
    "elbow_pitch_r_link",
    "wrist_roll_r_link",
  ),
  "UpperBody-Mobile-7": (
    "pelvis",
    "shoulder_roll_l_link",
    "elbow_pitch_l_link",
    "wrist_roll_l_link",
    "shoulder_roll_r_link",
    "elbow_pitch_r_link",
    "wrist_roll_r_link",
  ),
  "WholeBody-14": TIANGONG3_29DOF_BODY_NAMES,
}

# PD gains aligned with Retarget_X/configs/robots/tiangong3.yaml & URDF spec CSV
_ACTUATOR_SPECS = (
  # (pattern_list, effort_Nm, kp, kd, armature, action_scale)
  (["hip_pitch_.*_joint", "hip_roll_.*_joint"], 235.0, 300.0, 15.0, 0.030, 0.20),
  (["hip_yaw_.*_joint"], 150.0, 150.0, 7.5, 0.020, 0.25),
  (["knee_pitch_.*_joint"], 400.0, 350.0, 15.0, 0.040, 0.29),
  (["ankle_pitch_.*_joint"], 55.0, 55.0, 3.75, 0.010, 0.25),
  (["ankle_roll_.*_joint"], 55.0, 38.0, 2.10, 0.010, 0.36),
  (["waist_yaw_joint"], 200.0, 400.0, 7.5, 0.030, 0.25),
  (["waist_roll_joint", "waist_pitch_joint"], 150.0, 400.0, 15.0, 0.030, 0.25),
  (
    ["shoulder_pitch_.*_joint", "shoulder_roll_.*_joint"],
    90.0,
    150.0,
    7.4,
    0.015,
    0.15,
  ),
  (["shoulder_yaw_.*_joint", "elbow_pitch_.*_joint"], 50.0, 130.0, 5.9, 0.010, 0.15),
  (["elbow_yaw_.*_joint"], 40.0, 50.0, 5.0, 0.008, 0.20),
  (["wrist_pitch_.*_joint", "wrist_roll_.*_joint"], 40.0, 20.0, 2.0, 0.005, 0.35),
)

# Real-hardware 29-DOF actuator effort limits (Nm) matching Xmimic_sdk3 deploy.json & sdk_a_scene.xml
TIANGONG3_29DOF_HW_EFFORT_LIMITS: tuple[float, ...] = (
  235.0,
  235.0,
  150.0,
  400.0,
  55.0,
  55.0,
  235.0,
  235.0,
  150.0,
  400.0,
  55.0,
  55.0,
  91.0,
  91.0,
  91.0,
  90.0,
  90.0,
  50.0,
  50.0,
  40.0,
  40.0,
  40.0,
  90.0,
  90.0,
  50.0,
  50.0,
  40.0,
  40.0,
  40.0,
)

# Real-hardware calibrated 29-DOF torque-to-phase-current constants (Nm/A), empirically fitted
# from 4 Tiangong 3 power_board telemetry runs (2026-12-22) and aligned 1:1 with Xmimic_sdk3
# (`sdk_a_hardware.yaml::power_ct_scale`) and Stable_mimic (`tiangong3_to17_power_2700w_hw_aligned_v2.json`).
TIANGONG3_29DOF_POWER_CT_SCALE: tuple[float, ...] = (
  2.1,
  2.1,
  2.2,
  3.5,
  2.6,
  2.6,
  2.1,
  2.1,
  2.2,
  3.5,
  2.6,
  2.6,
  3.207,
  2.38,
  2.38,
  3.207,
  2.28,
  2.4,
  2.4,
  3.35,
  2.3,
  2.3,
  3.207,
  2.28,
  2.4,
  2.4,
  3.35,
  2.3,
  2.3,
)

# Real-hardware DC bus electrical power calibration constants (2026-12-22 Tiangong 3 BMS 50 ms redline).
TIANGONG3_POWER_IDLE_W: float = 168.0
TIANGONG3_POWER_EFFICIENCY: float = 0.85
TIANGONG3_POWER_WINDING_R_NOMINAL: float = 0.10
TIANGONG3_POWER_WINDING_R_DR_RANGE: tuple[float, float] = (0.08, 0.14)
TIANGONG3_POWER_PEAK_W: float = 2700.0
TIANGONG3_POWER_TORQUE_RATIO: float = 0.90

# v11_power_safe hardware-calibrated constants (aligned 1:1 with Xmimic_sdk3 PR #26/#31 & live
# Tiangong 3 EVT2 power_board FW 00.25 telemetry: R=0.12 ohm, bus sag ~48 V, single-leg 45 A switch).
TIANGONG3_V11_WINDING_R_NOMINAL: float = 0.12
TIANGONG3_V11_WINDING_R_DR_RANGE: tuple[float, float] = (0.10, 0.16)
TIANGONG3_V11_POWER_TORQUE_RATIO: float = 0.95
TIANGONG3_POWER_BUS_VOLT_MIN_NOMINAL: float = 48.0
TIANGONG3_POWER_BRANCH_GROUPS: dict[str, tuple[str, ...]] = {
  "left_leg": TIANGONG3_29DOF_JOINT_NAMES[0:6],
  "right_leg": TIANGONG3_29DOF_JOINT_NAMES[6:12],
  "waist": TIANGONG3_29DOF_JOINT_NAMES[12:15],
  "left_arm": TIANGONG3_29DOF_JOINT_NAMES[15:22],
  "right_arm": TIANGONG3_29DOF_JOINT_NAMES[22:29],
}
# Conservative per-branch DC bus current limits (A) @ 48 V:
# - Legs: 38.0 A hard (soft 85% = 32.3 A) keeps single-leg bursts safely below Run 1's 45.15 A peak
#   while preserving zero interior distortion during 1.54 m/s 10 kg fast walk (~28.7 A max/leg).
# - Waist / Arms: 22.0 A / 18.0 A protects chest power-board switches against heavy-dumbbell transients.
TIANGONG3_POWER_BRANCH_CURRENT_LIMITS_A: dict[str, float] = {
  "left_leg": 38.0,
  "right_leg": 38.0,
  "waist": 22.0,
  "left_arm": 18.0,
  "right_arm": 18.0,
}

# Hardware-aligned actuator specs (enforces real 91 Nm waist limits matching deploy.json)
_ACTUATOR_SPECS_HW_WAIST = tuple(
  (patterns, 91.0 if any("waist_" in p for p in patterns) else eff, kp, kd, arm, scale)
  for patterns, eff, kp, kd, arm, scale in _ACTUATOR_SPECS
)

# v10_sys0 damped waist actuator specs: eliminates kp=400/kd=7.5 underdamped 18.9 Hz waist_yaw chatter
# while keeping action_scale=0.25 100% compatible with v9 checkpoints and real 91 Nm effort limits.
_ACTUATOR_SPECS_V10_DAMPED_WAIST = tuple(
  (
    patterns,
    91.0 if any("waist_" in p for p in patterns) else eff,
    220.0
    if "waist_yaw_joint" in patterns
    else (250.0 if any("waist_" in p for p in patterns) else kp),
    12.0
    if "waist_yaw_joint" in patterns
    else (14.0 if any("waist_" in p for p in patterns) else kd),
    arm,
    scale,
  )
  for patterns, eff, kp, kd, arm, scale in _ACTUATOR_SPECS
)

TIANGONG3_29DOF_ACTION_SCALE: dict[str, float] = {}
for _patterns, _eff, _kp, _kd, _arm, _scale in _ACTUATOR_SPECS:
  for _p in _patterns:
    TIANGONG3_29DOF_ACTION_SCALE[_p] = _scale


def _load_tiangong3_robot_spec(xml_path: Path | None = None) -> mujoco.MjSpec:
  """Load Tiangong 3 MjSpec stripped of scene floor/lights/raw motors for mjlab Scene attachment."""
  path = Path(xml_path) if xml_path is not None else TIANGONG3_29DOF_XML
  if not path.exists():
    raise FileNotFoundError(f"Tiangong 3 MJCF not found at: {path}")
  spec = mujoco.MjSpec.from_file(str(path))
  # Strip world floor/visual scene geoms & pre-defined raw torque motors (mjlab adds terrain + position actuators)
  for g in list(spec.worldbody.geoms):
    spec.delete(g)
  for light in list(spec.worldbody.lights):
    spec.delete(light)
  for a in list(spec.actuators):
    spec.delete(a)
  # Ensure pelvis has an IMU site for builtin sensors if needed
  pelvis = spec.body("pelvis")
  if pelvis is not None and not any(s.name == "imu_in_pelvis" for s in pelvis.sites):
    pelvis.add_site(name="imu_in_pelvis", pos=[0.0, 0.0, 0.0])
  return spec


def get_tiangong3_bfm_robot_cfg(
  *,
  use_capsule_collision: bool = True,
  hardware_waist_effort: bool = False,
  effort_limit_scale: float = 1.0,
  waist_pd_preset: str = "default",
  xml_path: Path | None = None,
) -> EntityCfg:
  """Construct Tiangong 3 29-DOF EntityCfg with analytic capsule collisions enabled by default."""
  if effort_limit_scale <= 0.0:
    raise ValueError(f"effort_limit_scale must be positive; got {effort_limit_scale!r}")
  if waist_pd_preset == "v10_damped":
    specs = _ACTUATOR_SPECS_V10_DAMPED_WAIST
  elif hardware_waist_effort:
    specs = _ACTUATOR_SPECS_HW_WAIST
  else:
    specs = _ACTUATOR_SPECS
  actuators = tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=tuple(patterns),
      effort_limit=effort * float(effort_limit_scale),
      stiffness=kp,
      damping=kd,
      armature=armature,
    )
    for patterns, effort, kp, kd, armature, _ in specs
  )
  collisions: tuple[CollisionCfg, ...] = (
    (cast(CollisionCfg, Tiangong3CapsuleCollisionCfg()),)
    if use_capsule_collision
    else ()
  )
  return EntityCfg(
    spec_fn=lambda: _load_tiangong3_robot_spec(xml_path),
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.99916),
      joint_pos={
        "hip_pitch_.*_joint": -0.15,
        "knee_pitch_.*_joint": 0.30,
        "ankle_pitch_.*_joint": -0.15,
        "elbow_pitch_.*_joint": -0.35,
        "shoulder_roll_l_joint": 0.15,
        "shoulder_roll_r_joint": -0.15,
      },
      joint_vel={".*": 0.0},
    ),
    collisions=collisions,
    articulation=EntityArticulationInfoCfg(
      actuators=actuators,
      soft_joint_pos_limit_factor=0.95,
    ),
  )
