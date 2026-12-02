"""ScaleBFM global-frame tracking rewards (1:1 parity with ScaleTrack)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.tasks.scalebfm.mdp.commands import BfmMotionCommand
from mjlab.utils.lab_api.math import quat_error_magnitude

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def global_body_height(
  env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.3
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  err = torch.square(cmd.anchor_pos_w[..., 2] - cmd.robot_anchor_pos_w[..., 2])
  return torch.exp(-err / (std**2))


def global_body_pos(
  env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.3
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  err = torch.sum(torch.square(cmd.body_pos_w - cmd.robot_body_pos_w), dim=-1)
  return torch.exp(-err.mean(dim=-1) / (std**2))


def global_body_rot(
  env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 0.4
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  err = quat_error_magnitude(cmd.body_quat_w, cmd.robot_body_quat_w) ** 2
  return torch.exp(-err.mean(dim=-1) / (std**2))


def global_body_lin_vel(
  env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 1.0
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  err = torch.sum(torch.square(cmd.body_lin_vel_w - cmd.robot_body_lin_vel_w), dim=-1)
  return torch.exp(-err.mean(dim=-1) / (std**2))


def global_body_ang_vel(
  env: ManagerBasedRlEnv, command_name: str = "motion", std: float = 3.14
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  err = torch.sum(torch.square(cmd.body_ang_vel_w - cmd.robot_body_ang_vel_w), dim=-1)
  return torch.exp(-err.mean(dim=-1) / (std**2))
