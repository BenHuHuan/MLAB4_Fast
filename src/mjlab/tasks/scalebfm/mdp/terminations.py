"""ScaleBFM termination conditions (global body error > 0.5m, motion timeout, episode timeout)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.tasks.scalebfm.mdp.commands import BfmMotionCommand

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def time_out_bfm(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.episode_length_buf >= env.max_episode_length


def motion_time_out_bfm(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  return cmd.motion_time_out_mask()


def bad_global_body_pos(
  env: ManagerBasedRlEnv, command_name: str = "motion", threshold: float = 0.5
) -> torch.Tensor:
  cmd: BfmMotionCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  if cmd.is_evaluating:
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
  err = torch.norm(cmd.body_pos_w - cmd.robot_body_pos_w, dim=-1)
  return torch.any(err > threshold, dim=-1)
