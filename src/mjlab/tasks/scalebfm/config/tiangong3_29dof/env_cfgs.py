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
) -> ManagerBasedRlEnvCfg:
  """Create 1:1 ScaleBFM tracking environment for Tiangong 3 (29-DOF) on MuJoCo 4.0."""
  actor_future_idx = (0, 1, 2, 3, 4, -1)
  critic_future_idx = (0, 1, 2, 4, 8, 16, 32)

  policy_terms = {
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.base_ang_vel,
      noise=Unoise(n_min=-0.2, n_max=0.2),
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
      history_length=BFM_CONTEXT_SIZE,
      flatten_history_dim=False,
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-0.5, n_max=0.5),
      scale=0.05,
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

  actions: dict[str, ActionTermCfg] = {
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
  events: dict[str, EventTermCfg] = {
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=(foot_geom_pattern,)),
        "operation": "abs",
        "ranges": (0.3, 1.6),
        "shared_random": True,
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("waist_pitch_link",)),
        "operation": "add",
        "ranges": {0: (-0.025, 0.025), 1: (-0.05, 0.05), 2: (-0.05, 0.05)},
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
        "ranges": (0.0, 1.0),
      },
    ),
    "push_robot": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(1.0, 3.0),
      params={"velocity_range": VELOCITY_RANGE},
    ),
  }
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
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-1e-1),
    "joint_limit": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-10.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
    ),
    "survival": RewardTermCfg(func=mdp.is_alive, weight=1.0),
  }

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
          use_capsule_collision=use_capsule_collision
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
