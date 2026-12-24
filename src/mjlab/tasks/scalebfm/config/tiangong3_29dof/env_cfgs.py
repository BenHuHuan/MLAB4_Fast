"""ScaleBFM Tiangong 3 (29-DOF) ManagerBasedRlEnvCfg on MLAB4_Fast (MuJoCo 4.0)."""

from __future__ import annotations

from typing import Literal

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.scalebfm import mdp
from mjlab.tasks.scalebfm.assets.tiangong3_bfm import (
  TIANGONG3_29DOF_ACTION_SCALE,
  TIANGONG3_29DOF_BODY_NAMES,
  TIANGONG3_29DOF_MODE_CANDIDATES,
  TIANGONG3_POWER_BRANCH_CURRENT_LIMITS_A,
  TIANGONG3_POWER_BUS_VOLT_MIN_NOMINAL,
  TIANGONG3_POWER_PEAK_W,
  TIANGONG3_POWER_TORQUE_RATIO,
  TIANGONG3_POWER_WINDING_R_DR_RANGE,
  TIANGONG3_POWER_WINDING_R_NOMINAL,
  TIANGONG3_V11_POWER_TORQUE_RATIO,
  TIANGONG3_V11_WINDING_R_DR_RANGE,
  TIANGONG3_V11_WINDING_R_NOMINAL,
  get_tiangong3_bfm_robot_cfg,
)
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.tiangong_capsule_collision import TIANGONG3_CAPSULE_FOOT_GEOM_NAMES
from mjlab.viewer import ViewerConfig

BFM_CONTEXT_SIZE = 3

VELOCITY_RANGE = {
  "x": (-0.5, 0.5),
  "y": (-0.5, 0.5),
  "z": (-0.2, 0.2),
  "roll": (-0.52, 0.52),
  "pitch": (-0.52, 0.52),
  "yaw": (-0.78, 0.78),
}


def make_tiangong3_scalebfm_env_cfg(
  train_bank_dir: str = "",
  test_bank_dir: str = "",
  *,
  num_envs: int = 8192,
  use_capsule_collision: bool = True,
  play: bool = False,
  motion_bank_mode: Literal["auto", "gpu_cache", "cpu_memmap"] = "auto",
  gpu_cache_max_bytes: int | None = None,
  motion_bank_dtype: Literal["auto", "hybrid_fp16", "fp32"] = "auto",
  preset: Literal["v7", "v8_sys0", "v85_heft", "v10_sys0", "v11_power_safe"] = "v7",
  power_limit_w: float | None = None,
  power_torque_ratio: float | None = None,
  branch_current_limits_a: dict[str, float] | None = None,
) -> ManagerBasedRlEnvCfg:
  """Create 1:1 ScaleBFM tracking environment for Tiangong 3 (29-DOF) on MuJoCo 4.0.

  Args:
    preset:
      - ``"v7"``: Original baseline ScaleBFM tracking config (100% backward compatible).
      - ``"v8_sys0"``: Hardware-aligned System 0 upgrade adding 91 Nm real waist effort,
        0-40 ms proprioceptive latency DR, 0.50-1.35x PD gain & 0.80-1.0x effort DR,
        0-15 kg torso payload & aft CoM DR, 0.15-1.6 low-friction DR, and GPU-vectorized
        smoothness (action_acc_l2, joint_acc_l2), normalized torque barrier, CoT power,
        exact Tiangong 3 parallel-ankle ±50 Nm + singularity penalty, and arm-hip clearance.
      - ``"v85_heft"``: Everything in ``"v8_sys0"`` plus HEFT-inspired Windowed End-Effector
        Payload Curriculum (mid-episode 2-16 kg symmetric two-hand box pickup/carry/release
        and 1.5-10 kg asymmetric wrist wrenches with smooth ramp & WPC tilt guard).
      - ``"v10_sys0"``: Everything in ``"v85_heft"`` plus damped waist PD gains
        (yaw 220/12, roll/pitch 250/14 @ 91 Nm), focused waist yaw/roll tracking &
        smoothness penalties, bimanual inter-wrist pinch consistency reward, and
        tightened arm-hip clearance (0.168 m) — zero forgetting of kneel/walk/HEFT/8-mode teleop.
    power_limit_w:
      - ``None`` (default): Disabled; 100% backward compatible with existing presets.
      - Positive float (e.g. ``2700.0``): Opt-in hardware-calibrated Tiangong 3 whole-body
        DC bus electrical power limiter (`power_torque_ratio` pre-torque clamp + analytical
        power projection, `[0.08, 0.14]` Ohm winding-resistance reset DR, and two-stage
        90%/100% pre-clip + 50 ms substep power barrier rewards; `export_in_onnx=False`
        action-history parity preserved).
    power_torque_ratio:
      - Per-joint actuator & PD pre-torque limit scale when ``power_limit_w`` is enabled
        (default ``0.90``, matching onboard `torque_limit_scale: 0.9` on `Xmimic_sdk3`).
  """
  is_v8 = preset in ("v8_sys0", "v85_heft", "v10_sys0", "v11_power_safe")
  is_heft = preset in ("v85_heft", "v10_sys0", "v11_power_safe")
  is_v10 = preset in ("v10_sys0", "v11_power_safe")
  is_v11 = preset == "v11_power_safe"

  effective_power_limit_w: float | None = (
    float(power_limit_w)
    if power_limit_w is not None
    else (TIANGONG3_POWER_PEAK_W if is_v11 else None)
  )
  effective_power_torque_ratio: float = (
    float(power_torque_ratio)
    if power_torque_ratio is not None
    else (TIANGONG3_V11_POWER_TORQUE_RATIO if is_v11 else TIANGONG3_POWER_TORQUE_RATIO)
  )
  effective_branch_limits: dict[str, float] | None = (
    dict(branch_current_limits_a)
    if branch_current_limits_a is not None
    else (dict(TIANGONG3_POWER_BRANCH_CURRENT_LIMITS_A) if is_v11 else None)
  )
  effective_winding_r: float = (
    TIANGONG3_V11_WINDING_R_NOMINAL if is_v11 else TIANGONG3_POWER_WINDING_R_NOMINAL
  )
  effective_winding_r_dr: tuple[float, float] = (
    TIANGONG3_V11_WINDING_R_DR_RANGE if is_v11 else TIANGONG3_POWER_WINDING_R_DR_RANGE
  )
  obs_delay_max = 2 if (is_v8 and not play) else 0
  obs_delay_hold = 0.85 if (is_v8 and not play) else 0.0
  actor_future_idx = (0, 1, 2, 3, 4, -1)
  critic_future_idx = (0, 1, 2, 4, 8, 16, 32)

  policy_terms = {
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
      delay_min_lag=0,
      delay_max_lag=obs_delay_max,
      delay_hold_prob=obs_delay_hold,
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.base_ang_vel,
      noise=Unoise(n_min=-0.2, n_max=0.2),
      delay_min_lag=0,
      delay_max_lag=obs_delay_max,
      delay_hold_prob=obs_delay_hold,
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
      delay_min_lag=0,
      delay_max_lag=obs_delay_max,
      delay_hold_prob=obs_delay_hold,
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-0.5, n_max=0.5),
      scale=0.05,
      delay_min_lag=0,
      delay_max_lag=obs_delay_max,
      delay_hold_prob=obs_delay_hold,
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
  }

  policy_task_terms = {
    "target_body_pos": ObservationTermCfg(
      func=mdp.target_body_pos_future_to_robot_base_manual,
      params={"command_name": "motion", "future_idx": actor_future_idx},
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "target_body_pos_rel": ObservationTermCfg(
      func=mdp.target_body_pos_future_rel_to_robot_base_manual,
      params={"command_name": "motion", "future_idx": actor_future_idx},
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "target_body_rot": ObservationTermCfg(
      func=mdp.target_body_rot_future_to_robot_base_manual,
      params={"command_name": "motion", "future_idx": actor_future_idx},
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "target_body_rot_rel": ObservationTermCfg(
      func=mdp.target_body_rot_future_rel_to_robot_base_manual,
      params={"command_name": "motion", "future_idx": actor_future_idx},
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "timestamp": ObservationTermCfg(
      func=mdp.ref_motion_time_offsets_future_manual,
      params={"command_name": "motion", "future_idx": actor_future_idx},
    ),
  }

  critic_terms = {
    "root_height": ObservationTermCfg(
      func=mdp.base_height,
      params={"command_name": "motion"},
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "local_body_pos": ObservationTermCfg(
      func=mdp.local_body_pos,
      params={"command_name": "motion"},
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "local_body_rot": ObservationTermCfg(
      func=mdp.local_body_rot,
      params={"command_name": "motion"},
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "local_body_vel": ObservationTermCfg(
      func=mdp.local_body_vel,
      params={"command_name": "motion"},
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "local_body_ang_vel": ObservationTermCfg(
      func=mdp.local_body_ang_vel,
      params={"command_name": "motion"},
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      scale=0.05,
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
  }

  critic_task_terms = {
    "target_body_pos": ObservationTermCfg(
      func=mdp.target_body_pos_future_to_robot_base_manual,
      params={"command_name": "motion", "future_idx": critic_future_idx},
    ),
    "target_body_pos_rel": ObservationTermCfg(
      func=mdp.target_body_pos_future_rel_to_robot_base_manual,
      params={"command_name": "motion", "future_idx": critic_future_idx},
    ),
    "target_body_rot": ObservationTermCfg(
      func=mdp.target_body_rot_future_to_robot_base_manual,
      params={"command_name": "motion", "future_idx": critic_future_idx},
    ),
    "target_body_rot_rel": ObservationTermCfg(
      func=mdp.target_body_rot_future_rel_to_robot_base_manual,
      params={"command_name": "motion", "future_idx": critic_future_idx},
    ),
    "target_body_vel_rel": ObservationTermCfg(
      func=mdp.target_body_vel_future_rel_to_robot_base_manual,
      params={"command_name": "motion", "future_idx": critic_future_idx},
    ),
    "target_body_ang_vel_rel": ObservationTermCfg(
      func=mdp.target_body_ang_vel_future_rel_to_robot_base_manual,
      params={"command_name": "motion", "future_idx": critic_future_idx},
    ),
    "timestamp": ObservationTermCfg(
      func=mdp.ref_motion_time_offsets_future_manual,
      params={"command_name": "motion", "future_idx": critic_future_idx},
    ),
  }

  action_terms = {
    "actions": ObservationTermCfg(
      func=mdp.last_action,
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    )
  }
  mode_terms = {
    "mode": ObservationTermCfg(func=mdp.mode, params={"command_name": "motion"})
  }
  mode_mapping_terms = {
    "mode_mapping": ObservationTermCfg(
      func=mdp.mode_mapping,
      params={
        "command_name": "motion",
        "feature_dims_per_link": (3, 3, 6, 6),
        "with_time": True,
      },
    )
  }

  observations = {
    "policy": ObservationGroupCfg(
      terms=policy_terms,
      concatenate_terms=True,
      concatenate_dim=-1,
      enable_corruption=not play,
    ),
    "policy_task": ObservationGroupCfg(
      terms=policy_task_terms,
      concatenate_terms=True,
      concatenate_dim=-1,
      enable_corruption=not play,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      concatenate_dim=-1,
      enable_corruption=False,
    ),
    "critic_task": ObservationGroupCfg(
      terms=critic_task_terms,
      concatenate_terms=True,
      concatenate_dim=-1,
      enable_corruption=False,
    ),
    "action": ObservationGroupCfg(
      terms=action_terms,
      concatenate_terms=True,
      concatenate_dim=-1,
      enable_corruption=False,
    ),
    "mode": ObservationGroupCfg(
      terms=mode_terms,
      concatenate_terms=True,
      concatenate_dim=-1,
      enable_corruption=False,
    ),
    "mode_mapping": ObservationGroupCfg(
      terms=mode_mapping_terms,
      concatenate_terms=True,
      concatenate_dim=-1,
      enable_corruption=False,
    ),
  }

  if effective_power_limit_w is not None:
    actions: dict[str, ActionTermCfg] = {
      "joint_pos": mdp.PowerLimitedJointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=TIANGONG3_29DOF_ACTION_SCALE,
        use_default_offset=True,
        peak_power_w=effective_power_limit_w,
        winding_resistance_ohm=effective_winding_r,
        torque_limit_ratio=effective_power_torque_ratio,
        branch_current_limits_a=effective_branch_limits,
        bus_voltage_v=TIANGONG3_POWER_BUS_VOLT_MIN_NOMINAL,
      )
    }
  else:
    actions = {
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=TIANGONG3_29DOF_ACTION_SCALE,
        use_default_offset=True,
      )
    }

  commands: dict[str, CommandTermCfg] = {
    "motion": mdp.BfmMotionCommandCfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      train_bank_dir=train_bank_dir,
      test_bank_dir=test_bank_dir,
      anchor_body_name="pelvis",
      body_names=TIANGONG3_29DOF_BODY_NAMES,
      mode_candidates=TIANGONG3_29DOF_MODE_CANDIDATES,
      excluded_mode_indices=(4,),  # Disable unused VR-5 (mode 4); keep 8-row index layout for ONNX parity
      velocity_range=VELOCITY_RANGE,
      motion_bank_mode=motion_bank_mode,
      gpu_cache_max_bytes=gpu_cache_max_bytes,
      motion_bank_dtype=motion_bank_dtype,
    )
  }

  foot_geom_pattern = (
    "^(" + "|".join(TIANGONG3_CAPSULE_FOOT_GEOM_NAMES) + ")$"
    if use_capsule_collision
    else r"^ankle_roll_[lr]_link.*$"
  )
  push_vel_range = (
    {**VELOCITY_RANGE, "x": (-0.65, 0.65), "y": (-0.65, 0.65)}
    if is_v8
    else VELOCITY_RANGE
  )
  events: dict[str, EventTermCfg] = {
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=(foot_geom_pattern,)),
        "operation": "abs",
        "ranges": (0.15, 1.6) if is_v8 else (0.3, 1.6),
        "shared_random": True,
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("waist_pitch_link",)),
        "operation": "add",
        "ranges": (
          {0: (-0.12, 0.06), 1: (-0.05, 0.05), 2: (-0.05, 0.08)}
          if is_v8
          else {0: (-0.025, 0.025), 1: (-0.05, 0.05), 2: (-0.05, 0.05)}
        ),
      },
    ),
    "hand_mass": EventTermCfg(
      mode="startup",
      func=dr.body_mass,
      params={
        "asset_cfg": SceneEntityCfg(
          "robot", body_names=("wrist_roll_l_link", "wrist_roll_r_link")
        ),
        "operation": "add",
        # v11_power_safe: cap stacked inertial hand mass to 1.0 kg/hand alongside full-tilt 2-16 kg HEFT wrenches.
        "ranges": (0.0, 1.0) if (is_v11 or not is_v8) else (0.0, 2.5),
      },
    ),
    "push_robot": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(1.0, 3.0),
      params={"velocity_range": push_vel_range},
    ),
  }
  if is_v8:
    events["torso_payload"] = EventTermCfg(
      mode="startup",
      func=dr.body_mass,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("waist_pitch_link",)),
        "operation": "add",
        # v11_power_safe: cap stacked torso mass to 6 kg so torso+hands+16kg dumbbells stays physically liftable under 2.7kW/38A.
        "ranges": (0.0, 6.0) if is_v11 else (0.0, 15.0),
      },
    )
    events["pd_gains"] = EventTermCfg(
      mode="startup",
      func=dr.pd_gains,
      params={
        "asset_cfg": SceneEntityCfg("robot", actuator_names=[".*"]),
        # v11_power_safe: cap upper PD DR to 1.20x so 50ms executed copper loss (kp^2) isn't artificially inflated 1.82x.
        "kp_range": (0.55, 1.20) if is_v11 else (0.50, 1.35),
        "kd_range": (0.55, 1.20) if is_v11 else (0.50, 1.35),
        "operation": "scale",
      },
    )
    events["effort_derating"] = EventTermCfg(
      mode="startup",
      func=dr.effort_limits,
      params={
        "asset_cfg": SceneEntityCfg("robot", actuator_names=[".*"]),
        # Avoid double-derating below 0.80x when effort_limit_scale=0.95 is already active (0.95 * 0.85 = 0.8075x).
        "effort_limit_range": (
          (0.85, 1.00) if effective_power_limit_w is not None else (0.80, 1.00)
        ),
        "operation": "scale",
      },
    )
  if is_heft:
    events["heft_ee_payload"] = EventTermCfg(
      mode="step",
      func=mdp.WindowedEndEffectorPayload,
      params={
        "entity_name": "robot",
        "body_names": ("left_tcp_link", "right_tcp_link"),
        "p_unloaded": 0.20 if is_v11 else 0.25,
        "p_symmetric": 0.60 if is_v11 else 0.55,
        "immediate_prob": 0.60 if is_v11 else 0.45,
        "sym_box_kg_range": (2.0, 16.0),
        "asym_box_kg_range": (1.5, 10.0),
        "onset_s_range": (0.5, 4.0),
        "duration_s_range": (2.5, 6.5),
        "ramp_s": 0.30,
        "horiz_sway_n_at_12kg": 14.0 if is_v11 else 12.0,
        "wrist_torque_nm_at_12kg": 4.0 if is_v11 else 3.5,
        # v11_power_safe: keep 100% dumbbell load through double-knee kneel pitches (up to 68 deg).
        "tilt_gate_deg_range": (68.0, 82.0) if is_v11 else (28.0, 48.0),
      },
    )
  if effective_power_limit_w is not None:
    events["hardware_safety_power_dr"] = EventTermCfg(
      mode="reset",
      func=mdp.randomize_power_limit_params,
      params={
        "action_name": "joint_pos",
        "winding_r_range": effective_winding_r_dr,
      },
    )
  if play:
    events = {}

  rewards: dict[str, RewardTermCfg] = {
    "motion_body_height": RewardTermCfg(
      func=mdp.global_body_height,
      weight=0.5,
      params={"command_name": "motion", "std": 0.3},
    ),
    "motion_body_pos": RewardTermCfg(
      func=mdp.global_body_pos,
      weight=1.0,
      params={"command_name": "motion", "std": 0.3},
    ),
    "motion_body_rot": RewardTermCfg(
      func=mdp.global_body_rot,
      weight=1.0,
      params={"command_name": "motion", "std": 0.4},
    ),
    "motion_body_lin_vel": RewardTermCfg(
      func=mdp.global_body_lin_vel,
      weight=1.0,
      params={"command_name": "motion", "std": 1.0},
    ),
    "motion_body_ang_vel": RewardTermCfg(
      func=mdp.global_body_ang_vel,
      weight=1.0,
      params={"command_name": "motion", "std": 3.14},
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.action_rate_l2, weight=-0.12 if is_v8 else -1e-1
    ),
    "joint_limit": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-10.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "survival": RewardTermCfg(func=mdp.is_alive, weight=1.0),
  }
  if is_v8:
    rewards["action_acc_l2"] = RewardTermCfg(func=mdp.action_acc_l2, weight=-0.03)
    rewards["joint_acc_l2"] = RewardTermCfg(
      func=mdp.joint_acc_l2,
      weight=-2.5e-7,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    )
    rewards["normalized_torque_barrier"] = RewardTermCfg(
      func=mdp.NormalizedTorqueBarrier,
      weight=-0.08,
      params={"entity_name": "robot", "threshold": 0.80, "barrier_scale": 4.0},
    )
    rewards["mechanical_power_cot"] = RewardTermCfg(
      func=mdp.MechanicalPowerCot,
      weight=-0.03,
      params={"entity_name": "robot", "robot_mass_kg": 65.82},
    )
    rewards["parallel_ankle_motor_singularity"] = RewardTermCfg(
      func=mdp.ParallelAnkleMotorAndSingularityPenalty,
      weight=-0.15,
      params={
        "entity_name": "robot",
        "motor_limit_nm": 50.0,
        "sat_threshold": 0.85,
        "sat_barrier_scale": 6.0,
        "singularity_scale": 8.0,
      },
    )
    rewards["arm_hip_clearance"] = RewardTermCfg(
      func=mdp.ArmHipClearancePenalty,
      weight=-7.0 if is_v10 else (-6.0 if is_heft else -2.5),
      params={
        "entity_name": "robot",
        "hip_margin_m": 0.168 if is_v10 else (0.160 if is_heft else 0.145),
        "knee_margin_m": 0.145 if is_heft else 0.135,
      },
    )
  if is_v10:
    rewards["waist_joint_tracking"] = RewardTermCfg(
      func=mdp.WaistJointTrackingReward,
      weight=0.80,
      params={
        "command_name": "motion",
        "entity_name": "robot",
        "std": 0.22,
        "axis_weights": (1.6, 1.3, 0.7),
      },
    )
    rewards["waist_smoothness"] = RewardTermCfg(
      func=mdp.WaistSmoothnessPenalty,
      weight=-0.15,
      params={
        "entity_name": "robot",
        "vel_scale": 0.02,
        "rate_scale": 1.0,
        "acc_scale": 0.35,
        "vel_weights": (2.0, 1.5, 0.6),
        "act_weights": (2.5, 2.0, 1.0),
      },
    )
    rewards["bimanual_pinch_consistency"] = RewardTermCfg(
      func=mdp.BimanualPinchConsistencyReward,
      weight=0.55,
      params={
        "command_name": "motion",
        "width_std": 0.06,
        "vec_std": 0.10,
        "close_thresh_m": 0.65,
        "far_weight": 0.40,
      },
    )
  if effective_power_limit_w is not None:
    # v11_power_safe: calibrated barrier scale (-6.0/s @ 100%, max_cost=10.0 -> <= -1.2/step)
    # prevents critic value shock or refusal-to-stand while firmly suppressing >2.7kW / >38A spikes.
    p_slope = 3.0 if is_v11 else 6.0
    p_tail = 1.0 if is_v11 else 1.5
    p_max_cost = 10.0 if is_v11 else 40.0
    rewards["total_power_limit_margin"] = RewardTermCfg(
      func=mdp.TotalPowerLimitMargin,
      weight=-1.5 if is_v11 else -4.0,
      params={
        "action_name": "joint_pos",
        "soft_ratio": 0.90,
        "barrier_mode": "two_stage",
        "over_limit_slope": p_slope,
        "tail_slope": p_tail,
        "max_cost": p_max_cost,
      },
    )
    rewards["total_power_50ms_margin"] = RewardTermCfg(
      func=mdp.TotalPower50msMargin,
      weight=-2.0 if is_v11 else -4.0,
      params={
        "action_name": "joint_pos",
        "soft_ratio": 0.90,
        "barrier_mode": "two_stage",
        "over_limit_slope": p_slope,
        "tail_slope": p_tail,
        "max_cost": p_max_cost,
      },
    )
    if effective_branch_limits is not None:
      rewards["branch_power_limit_margin"] = RewardTermCfg(
        func=mdp.PerBranchPowerLimitMargin,
        weight=-1.0 if is_v11 else -3.0,
        params={
          "action_name": "joint_pos",
          "soft_ratio": 0.85,
          "barrier_mode": "two_stage",
          "over_limit_slope": p_slope,
          "tail_slope": p_tail,
          "max_cost": p_max_cost,
        },
      )
      rewards["branch_power_50ms_margin"] = RewardTermCfg(
        func=mdp.PerBranchPower50msMargin,
        weight=-1.5 if is_v11 else -3.0,
        params={
          "action_name": "joint_pos",
          "soft_ratio": 0.85,
          "barrier_mode": "two_stage",
          "over_limit_slope": p_slope,
          "tail_slope": p_tail,
          "max_cost": p_max_cost,
        },
      )

  terminations: dict[str, TerminationTermCfg] = {
    "time_out": TerminationTermCfg(func=mdp.time_out_bfm, time_out=True),
    "motion_time_out": TerminationTermCfg(
      func=mdp.motion_time_out_bfm, time_out=True, params={"command_name": "motion"}
    ),
    "body_pos": TerminationTermCfg(
      func=mdp.bad_global_body_pos, params={"command_name": "motion", "threshold": 0.5}
    ),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={
        "robot": get_tiangong3_bfm_robot_cfg(
          use_capsule_collision=use_capsule_collision,
          hardware_waist_effort=is_v8 or (effective_power_limit_w is not None),
          effort_limit_scale=effective_power_torque_ratio
          if effective_power_limit_w is not None
          else 1.0,
          waist_pd_preset="v10_damped" if is_v10 else "default",
        )
      },
      num_envs=num_envs,
      env_spacing=2.5,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="pelvis",
      distance=2.8,
      fovy=55.0,
      elevation=-5.0,
      azimuth=120.0,
    ),
    sim=SimulationCfg(
      nconmax=45,
      njmax=280,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
      ),
    ),
    decimation=4,
    episode_length_s=int(1e9) if play else 10.0,
  )
