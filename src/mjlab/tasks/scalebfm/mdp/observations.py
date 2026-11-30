"""ScaleBFM 7-group observations with L3 deduplicated 9-frame union cache and zero-sync indexing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.tasks.scalebfm.mdp.commands import BfmMotionCommand
from mjlab.tasks.scalebfm.mdp.math_utils import quat_to_tan_norm
from mjlab.utils.lab_api.math import quat_apply, quat_conjugate, quat_mul

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def local_body_pos(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  nb = len(cmd.cfg.body_names)
  heading_inv = cmd.get_robot_heading_quat_inv().unsqueeze(-2).expand(-1, nb, -1)
  rel = quat_apply(
    heading_inv, cmd.robot_body_pos_w - cmd.robot_anchor_pos_w.unsqueeze(-2)
  )
  # Static integer indexing (zero bool-mask nonzero() sync -> CUDA Graph safe!).
  if cmd.motion_anchor_body_index == 0:
    return rel[:, 1:, :].reshape(env.num_envs, -1)
  return torch.index_select(rel, 1, cmd.non_anchor_body_indices).reshape(
    env.num_envs, -1
  )


def local_body_rot(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  nb = len(cmd.cfg.body_names)
  heading_inv = cmd.get_robot_heading_quat_inv().unsqueeze(-2).expand(-1, nb, -1)
  rot = quat_to_tan_norm(quat_mul(heading_inv, cmd.robot_body_quat_w))
  return rot.reshape(env.num_envs, -1)


def local_body_vel(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  nb = len(cmd.cfg.body_names)
  heading_inv = cmd.get_robot_heading_quat_inv().unsqueeze(-2).expand(-1, nb, -1)
  vel = quat_apply(heading_inv, cmd.robot_body_lin_vel_w)
  return vel.reshape(env.num_envs, -1)


def local_body_ang_vel(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  nb = len(cmd.cfg.body_names)
  heading_inv = cmd.get_robot_heading_quat_inv().unsqueeze(-2).expand(-1, nb, -1)
  avel = quat_apply(heading_inv, cmd.robot_body_ang_vel_w)
  return avel.reshape(env.num_envs, -1)


def base_height(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  return cmd.robot_anchor_pos_w[..., 2:]


def mode(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  return cmd.mode


def mode_mapping(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  feature_dims_per_link: tuple[int, ...] = (3, 3, 6, 6),
  with_time: bool = True,
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  return cmd.get_mode_mapping(
    feature_dims_per_link=feature_dims_per_link, with_time=with_time
  )


def ref_motion_time_offsets_future_manual(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  future_idx: tuple[int, ...] = (0, 1, 2, 3, 4, -1),
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  dedup = cmd.get_dedup_task_obs(future_idx, "time_offsets")
  if dedup is not None:
    return dedup
  return cmd.time_offsets_future_manual(future_idx)


def target_body_pos_future_to_robot_base_manual(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  future_idx: tuple[int, ...] = (0, 1, 2, 3, 4, -1),
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  dedup = cmd.get_dedup_task_obs(future_idx, "target_pos")
  if dedup is not None:
    return dedup
  nb, nf = len(cmd.cfg.body_names), len(future_idx)
  q_inv = cmd.get_robot_anchor_quat_inv()[:, None, None, :].expand(-1, nf, nb, -1)
  bp = cmd.body_pos_w_future_manual(future_idx)
  out = quat_apply(q_inv, bp - cmd.robot_anchor_pos_w[:, None, None, :])
  return out.reshape(env.num_envs, nf, -1)


def target_body_pos_future_rel_to_robot_base_manual(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  future_idx: tuple[int, ...] = (0, 1, 2, 3, 4, -1),
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  dedup = cmd.get_dedup_task_obs(future_idx, "target_pos_rel")
  if dedup is not None:
    return dedup
  nb, nf = len(cmd.cfg.body_names), len(future_idx)
  q_inv = cmd.get_robot_anchor_quat_inv()[:, None, None, :].expand(-1, nf, nb, -1)
  bp = cmd.body_pos_w_future_manual(future_idx)
  out = quat_apply(q_inv, bp - cmd.robot_body_pos_w[:, None, :, :])
  return out.reshape(env.num_envs, nf, -1)


def target_body_rot_future_to_robot_base_manual(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  future_idx: tuple[int, ...] = (0, 1, 2, 3, 4, -1),
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  dedup = cmd.get_dedup_task_obs(future_idx, "target_rot")
  if dedup is not None:
    return dedup
  nb, nf = len(cmd.cfg.body_names), len(future_idx)
  q_inv = cmd.get_robot_anchor_quat_inv()[:, None, None, :].expand(-1, nf, nb, -1)
  out = quat_to_tan_norm(quat_mul(q_inv, cmd.body_quat_w_future_manual(future_idx)))
  return out.reshape(env.num_envs, nf, -1)


def target_body_rot_future_rel_to_robot_base_manual(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  future_idx: tuple[int, ...] = (0, 1, 2, 3, 4, -1),
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  dedup = cmd.get_dedup_task_obs(future_idx, "target_rot_rel")
  if dedup is not None:
    return dedup
  nb, nf = len(cmd.cfg.body_names), len(future_idx)
  q_inv = cmd.get_robot_anchor_quat_inv()[:, None, None, :].expand(-1, nf, nb, -1)
  q_fwd = cmd.robot_anchor_quat_w[:, None, None, :].expand(-1, nf, nb, -1)
  bq = cmd.body_quat_w_future_manual(future_idx)
  rel = quat_mul(
    bq, quat_conjugate(cmd.robot_body_quat_w)[:, None, :, :].expand(-1, nf, -1, -1)
  )
  rel_base = quat_mul(quat_mul(q_inv, rel), q_fwd)
  return quat_to_tan_norm(rel_base).reshape(env.num_envs, nf, -1)


def target_body_vel_future_rel_to_robot_base_manual(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  future_idx: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32),
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  dedup = cmd.get_dedup_task_obs(future_idx, "target_vel_rel")
  if dedup is not None:
    return dedup
  nb, nf = len(cmd.cfg.body_names), len(future_idx)
  q_inv = cmd.get_robot_anchor_quat_inv()[:, None, None, :].expand(-1, nf, nb, -1)
  bv = cmd.body_lin_vel_w_future_manual(future_idx)
  out = quat_apply(q_inv, bv - cmd.robot_body_lin_vel_w[:, None, :, :])
  return out.reshape(env.num_envs, nf, -1)


def target_body_ang_vel_future_rel_to_robot_base_manual(
  env: ManagerBasedRlEnv,
  command_name: str = "motion",
  future_idx: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32),
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  dedup = cmd.get_dedup_task_obs(future_idx, "target_ang_vel_rel")
  if dedup is not None:
    return dedup
  nb, nf = len(cmd.cfg.body_names), len(future_idx)
  q_inv = cmd.get_robot_anchor_quat_inv()[:, None, None, :].expand(-1, nf, nb, -1)
  bav = cmd.body_ang_vel_w_future_manual(future_idx)
  out = quat_apply(q_inv, bav - cmd.robot_body_ang_vel_w[:, None, :, :])
  return out.reshape(env.num_envs, nf, -1)
