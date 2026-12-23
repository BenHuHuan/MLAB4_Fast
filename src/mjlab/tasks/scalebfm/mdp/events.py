"""ScaleBFM v8.5 HEFT-inspired GPU-vectorized, CUDA-Graph-safe end-effector payload events."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class WindowedEndEffectorPayload:
  """Branchless CUDA-Graph-safe HEFT Windowed Payload Curriculum (WPC) on robot hands/TCPs.

  Simulates realistic mid-episode box pickup, two-hand symmetric carry (up to 16 kg total),
  asymmetric/single-hand load shifts (up to 10 kg), and smooth release directly in world frame
  on ``left_tcp_link`` and ``right_tcp_link`` via ``xfrc_applied``.

  Zero ``.item()``, zero ``.any()``, zero ``.nonzero()``, static tensor shapes — 100% safe
  inside ``MLAB4_Fast`` ``EnvFullStepGraph`` CUDA Graph capture.
  """

  _cuda_graph_safe: bool = True

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self._entity_name: str = cfg.params.get("entity_name", "robot")
    self._asset: Entity = env.scene[self._entity_name]
    self._num_envs: int = env.num_envs
    self._device = env.device
    self._dt: float = float(env.step_dt)

    body_names = cfg.params.get("body_names", ("left_tcp_link", "right_tcp_link"))
    bmap = {name: i for i, name in enumerate(self._asset.body_names)}
    resolved = [bmap[n] for n in body_names if n in bmap]
    if len(resolved) != 2:
      # Fallback to wrist_roll links if tcp links are absent
      resolved = [bmap["wrist_roll_l_link"], bmap["wrist_roll_r_link"]]
    # Pre-allocate device tensor (never Python list[int]) for zero-H2D CUDA Graph capture!
    self._body_ids: torch.Tensor = torch.tensor(
      resolved, dtype=torch.long, device=self._device
    )

    self._p_unloaded: float = float(cfg.params.get("p_unloaded", 0.25))
    self._p_symmetric: float = float(cfg.params.get("p_symmetric", 0.55))
    self._immediate_prob: float = float(cfg.params.get("immediate_prob", 0.45))
    self._sym_box_kg_range: tuple[float, float] = tuple(
      cfg.params.get("sym_box_kg_range", (2.0, 16.0))
    )
    self._asym_box_kg_range: tuple[float, float] = tuple(
      cfg.params.get("asym_box_kg_range", (1.5, 10.0))
    )
    self._onset_s_range: tuple[float, float] = tuple(
      cfg.params.get("onset_s_range", (0.5, 4.0))
    )
    self._duration_s_range: tuple[float, float] = tuple(
      cfg.params.get("duration_s_range", (2.5, 6.5))
    )
    self._ramp_s: float = max(float(cfg.params.get("ramp_s", 0.30)), self._dt)
    self._horiz_sway_n_at_12kg: float = float(
      cfg.params.get("horiz_sway_n_at_12kg", 12.0)
    )
    self._wrist_torque_nm_at_12kg: float = float(
      cfg.params.get("wrist_torque_nm_at_12kg", 3.5)
    )
    tilt_lo_deg, tilt_hi_deg = cfg.params.get("tilt_gate_deg_range", (28.0, 48.0))
    self._tilt_cos_hi: float = math.cos(math.radians(float(tilt_lo_deg)))
    self._tilt_cos_lo: float = math.cos(math.radians(float(tilt_hi_deg)))
    self._tilt_cos_span: float = max(self._tilt_cos_hi - self._tilt_cos_lo, 1e-4)

    N = self._num_envs
    dev = self._device
    self._timer = torch.zeros(N, device=dev, dtype=torch.float32)
    self._t_on = torch.zeros(N, device=dev, dtype=torch.float32)
    self._t_off = torch.zeros(N, device=dev, dtype=torch.float32)
    self._t_cycle = torch.full((N,), 6.0, device=dev, dtype=torch.float32)
    # Target per-hand world force [N, 2, 3] and torque [N, 2, 3]
    self._target_f = torch.zeros((N, 2, 3), device=dev, dtype=torch.float32)
    self._target_t = torch.zeros((N, 2, 3), device=dev, dtype=torch.float32)
    self._resample_masked(torch.ones(N, device=dev, dtype=torch.bool))

  def _resample_masked(self, mask: torch.Tensor) -> None:
    N = self._num_envs
    dev = self._device
    u = torch.rand(N, device=dev)

    # Regime: 0 = unloaded, 1 = symmetric two-hand box, 2 = asymmetric / single-hand
    is_sym = (u >= self._p_unloaded) & (u < (self._p_unloaded + self._p_symmetric))
    is_asym = u >= (self._p_unloaded + self._p_symmetric)

    lo_s, hi_s = self._sym_box_kg_range
    lo_a, hi_a = self._asym_box_kg_range
    m_sym = lo_s + (hi_s - lo_s) * torch.rand(N, device=dev)
    m_asym = lo_a + (hi_a - lo_a) * torch.rand(N, device=dev)
    m_total = torch.where(
      is_sym, m_sym, torch.where(is_asym, m_asym, torch.zeros_like(m_sym))
    )

    # Symmetric: ~50/50 split (with +-10% hand jitter); Asymmetric: 0..100% split
    frac_sym = 0.40 + 0.20 * torch.rand(N, device=dev)
    frac_asym = torch.rand(N, device=dev)
    frac_l = torch.where(is_sym, frac_sym, frac_asym)
    frac_r = 1.0 - frac_l

    fz_l = -9.81 * m_total * frac_l
    fz_r = -9.81 * m_total * frac_r

    # Horizontal carry-sway inertia & wrist gravitational moment scaled by payload
    scale = (m_total / 12.0).clamp(max=1.5)
    fxy = (torch.rand((N, 2, 2), device=dev) * 2.0 - 1.0) * (
      self._horiz_sway_n_at_12kg * scale.view(N, 1, 1)
    )
    fz = torch.stack((fz_l, fz_r), dim=-1).unsqueeze(-1)
    new_f = torch.cat((fxy, fz), dim=-1)  # [N, 2, 3]

    txy = (torch.rand((N, 2, 2), device=dev) * 2.0 - 1.0) * (
      self._wrist_torque_nm_at_12kg * scale.view(N, 1, 1)
    )
    tz = torch.zeros((N, 2, 1), device=dev)
    new_t = torch.cat((txy, tz), dim=-1)  # [N, 2, 3]

    # Fraction of loaded episodes start already carrying (t_on = 0), rest pick up mid-episode
    immediate = torch.rand(N, device=dev) < self._immediate_prob
    on_lo, on_hi = self._onset_s_range
    dur_lo, dur_hi = self._duration_s_range
    new_on = torch.where(
      immediate,
      torch.zeros(N, device=dev),
      on_lo + (on_hi - on_lo) * torch.rand(N, device=dev),
    )
    new_dur = dur_lo + (dur_hi - dur_lo) * torch.rand(N, device=dev)
    new_off = new_on + new_dur
    new_cycle = new_off + 0.8 + 1.5 * torch.rand(N, device=dev)

    m3 = mask.view(N, 1, 1)
    # Strict in-place updates so captured CUDA Graphs always mutate the same buffer addresses!
    self._timer.copy_(torch.where(mask, torch.zeros_like(self._timer), self._timer))
    self._t_on.copy_(torch.where(mask, new_on, self._t_on))
    self._t_off.copy_(torch.where(mask, new_off, self._t_off))
    self._t_cycle.copy_(torch.where(mask, new_cycle, self._t_cycle))
    self._target_f.copy_(torch.where(m3, new_f, self._target_f))
    self._target_t.copy_(torch.where(m3, new_t, self._target_t))

  def __call__(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None = None, **_kwargs
  ) -> None:
    del env_ids
    # Branchless reset / cycle detection
    need_resample = (env.episode_length_buf <= 1) | (self._timer >= self._t_cycle)
    self._resample_masked(need_resample)

    t = self._timer
    # Smooth linear ramp-up over ramp_s at t_on and ramp-down over ramp_s at t_off
    up = ((t - self._t_on) / self._ramp_s).clamp(0.0, 1.0)
    down = ((self._t_off + self._ramp_s - t) / self._ramp_s).clamp(0.0, 1.0)
    env_alpha = torch.minimum(up, down)

    # HEFT WPC safe tilt attenuation: attenuate smoothly across tilt_gate_deg_range (default 28 -> 48 deg)
    # so heavy downward hand wrenches never pull torso pitch past 65 deg during double-knee kneel descent.
    # projected_gravity_b[:, 2] is -cos(tilt_angle) in [-1, 1]
    cos_tilt = (-self._asset.data.projected_gravity_b[:, 2]).clamp(-1.0, 1.0)
    tilt_gate = ((cos_tilt - self._tilt_cos_lo) / self._tilt_cos_span).clamp(0.0, 1.0)

    gain = (env_alpha * tilt_gate).view(self._num_envs, 1, 1)
    forces = self._target_f * gain
    torques = self._target_t * gain

    self._asset.write_external_wrench_to_sim(
      forces, torques, env_ids=None, body_ids=self._body_ids
    )
    self._timer.add_(self._dt)
