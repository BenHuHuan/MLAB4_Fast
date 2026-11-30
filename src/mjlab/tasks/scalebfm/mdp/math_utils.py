"""Analytic quaternion heading and 6D tangent-normal helpers matching ScaleBFM (wxyz convention).

All helpers are algebraically identical to ``quat_apply(q, e_x)`` / ``quat_apply(q, e_z)``
(including for non-unit quaternions) while eliminating intermediate zero-tensor allocations.
"""

from __future__ import annotations

import torch
from torch import Tensor


def calc_heading(q: Tensor) -> Tensor:
  """Compute yaw heading angle from wxyz quaternion ``q`` (zero temporary allocations)."""
  w = q[..., 0]
  x = q[..., 1]
  y = q[..., 2]
  z = q[..., 3]
  rot_x = 1.0 - 2.0 * (y * y + z * z)
  rot_y = 2.0 * (x * y + w * z)
  return torch.atan2(rot_y, rot_x)


def calc_heading_quat(q: Tensor) -> Tensor:
  """Compute pure-yaw wxyz quaternion matching ``q`` heading."""
  half = 0.5 * calc_heading(q)
  zeros = torch.zeros_like(half)
  return torch.stack((torch.cos(half), zeros, zeros, torch.sin(half)), dim=-1)


def calc_heading_quat_inv(q: Tensor) -> Tensor:
  """Compute inverse pure-yaw wxyz quaternion removing ``q`` heading."""
  half = -0.5 * calc_heading(q)
  zeros = torch.zeros_like(half)
  return torch.stack((torch.cos(half), zeros, zeros, torch.sin(half)), dim=-1)


def quat_to_tan_norm(q: Tensor) -> Tensor:
  """Analytic 6D tangent-normal representation ``[R @ e_x, R @ e_z]`` for wxyz quaternion ``q``.

  Exact algebraic equivalent of concatenating ``quat_apply(q, [1, 0, 0])`` and
  ``quat_apply(q, [0, 0, 1])`` without allocating reference basis tensors.
  """
  w = q[..., 0]
  x = q[..., 1]
  y = q[..., 2]
  z = q[..., 3]

  xx = x * x
  yy = y * y
  zz = z * z
  xy = x * y
  xz = x * z
  yz = y * z
  wx = w * x
  wy = w * y
  wz = w * z

  t0 = 1.0 - 2.0 * (yy + zz)
  t1 = 2.0 * (xy + wz)
  t2 = 2.0 * (xz - wy)
  n0 = 2.0 * (xz + wy)
  n1 = 2.0 * (yz - wx)
  n2 = 1.0 - 2.0 * (xx + yy)
  return torch.stack((t0, t1, t2, n0, n1, n2), dim=-1)
