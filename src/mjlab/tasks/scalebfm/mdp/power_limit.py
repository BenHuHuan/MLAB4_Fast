"""Hardware-aligned whole-body DC bus electrical power limit for Tiangong 3 on MLAB4_Fast.

Implements the exact analytical direction-preserving projection, calibrated Tiangong 3
electrical power model (`P_total = P_idle + sum(max(0, tau * dq)) / eff + sum((tau / ct)^2 * R)`),
two-stage 90% / 100% soft-to-steep barrier penalties, CUDA-Graph-safe substep-resolution
50 ms rolling power tracker, reset-event winding resistance DR, and 3-level alarm monitor
aligned 1:1 with `Xmimic_sdk3` (`sdk/common/torque_limiter.py`, PR #26) and `Stable_mimic`
(`src/tasks/stable_mimic/sdk_transfer/hardware_safety.py`, v2).

All runtime GPU operations are strictly branchless, zero-`.item()`, invariant-`data_ptr()`,
and 100% compatible with `MLAB4_Fast` `EnvFullStepGraph` full-step CUDA Graph capture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg
from mjlab.tasks.scalebfm.assets.tiangong3_bfm import (
  TIANGONG3_29DOF_HW_EFFORT_LIMITS,
  TIANGONG3_29DOF_JOINT_NAMES,
  TIANGONG3_29DOF_POWER_CT_SCALE,
  TIANGONG3_POWER_EFFICIENCY,
  TIANGONG3_POWER_IDLE_W,
  TIANGONG3_POWER_PEAK_W,
  TIANGONG3_POWER_TORQUE_RATIO,
  TIANGONG3_POWER_WINDING_R_DR_RANGE,
  TIANGONG3_POWER_WINDING_R_NOMINAL,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def _positive_finite(val: float, name: str) -> float:
  f = float(val)
  if not math.isfinite(f) or f <= 0.0:
    raise ValueError(f"{name} must be finite and positive; got {val!r}")
  return f


def estimate_total_electrical_power_torch(
  tau: torch.Tensor,
  dq: torch.Tensor,
  ct_scale: torch.Tensor | None,
  winding_r: torch.Tensor | float | None,
  efficiency: float = TIANGONG3_POWER_EFFICIENCY,
  idle_power_w: float = TIANGONG3_POWER_IDLE_W,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Differentiable DC bus electrical power `(P_total, a_copper, b_mech)` with shape `[N, 1]`.

  Matches `Xmimic_sdk3/sdk/common/torque_limiter.py::estimate_total_electrical_power_w`
  and `Stable_mimic/src/tasks/stable_mimic/sdk_transfer/hardware_safety.py`:
    `P_total = idle_power_w + sum(max(0, tau_i * dq_i)) / efficiency + sum((tau_i / ct_i)^2 * R_i)`
  """
  b_mech = torch.sum(torch.clamp(tau * dq, min=0.0), dim=-1, keepdim=True) / float(
    efficiency
  )
  if winding_r is not None and ct_scale is not None:
    currents = tau / ct_scale
    a_copper = torch.sum((currents * currents) * winding_r, dim=-1, keepdim=True)
  else:
    a_copper = torch.zeros_like(b_mech)
  return float(idle_power_w) + a_copper + b_mech, a_copper, b_mech


def estimate_total_electrical_power_numpy(
  tau: np.ndarray,
  dq: np.ndarray,
  ct_scale: np.ndarray | None = None,
  winding_r: np.ndarray | float | None = None,
  efficiency: float = TIANGONG3_POWER_EFFICIENCY,
  idle_power_w: float = TIANGONG3_POWER_IDLE_W,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Reference float64 NumPy DC bus electrical power estimator."""
  tau_arr = np.asarray(tau, dtype=np.float64)
  dq_arr = np.asarray(dq, dtype=np.float64)
  b_mech = np.sum(np.maximum(0.0, tau_arr * dq_arr), axis=-1, keepdims=True) / float(
    efficiency
  )
  if winding_r is not None and ct_scale is not None:
    currents = tau_arr / np.asarray(ct_scale, dtype=np.float64)
    a_copper = np.sum(
      (currents * currents) * np.asarray(winding_r, dtype=np.float64),
      axis=-1,
      keepdims=True,
    )
  else:
    a_copper = np.zeros_like(b_mech)
  return float(idle_power_w) + a_copper + b_mech, a_copper, b_mech


def clamp_pd_target_by_total_power_torch(
  q_target: torch.Tensor,
  q_meas: torch.Tensor,
  dq: torch.Tensor,
  kp: torch.Tensor,
  kd: torch.Tensor,
  ct_scale: torch.Tensor | None,
  winding_r: torch.Tensor | float | None,
  peak_power_w: torch.Tensor | float,
  *,
  idle_power_w: float = TIANGONG3_POWER_IDLE_W,
  efficiency: float = TIANGONG3_POWER_EFFICIENCY,
  safety_margin: float = 1e-6,
  tau_cap: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Exact direction-preserving PD-target projection onto the whole-body DC bus power cap.

  Optionally pre-clamps per-joint PD targets to `tau_cap` (e.g., 90% of hardware effort,
  matching `Xrobot3`'s torque-limit -> power-limit execution order), then scales all joint
  PD torques by one shared scalar `alpha in (0, 1]` solving
  `a_copper * alpha^2 + b_mech * alpha = peak_power_w - idle_power_w` via the
  cancellation-free quadratic root. Unsaturated samples preserve `q_target` bit-for-bit.

  Returns:
    `(q_safe, alpha, p_before, p_after)` where `alpha/p_*` have shape `[N, 1]`.
  """
  if tau_cap is not None:
    damping_pos = kd * dq
    q_min = q_meas + (damping_pos - tau_cap) / kp
    q_max = q_meas + (damping_pos + tau_cap) / kp
    q_work = torch.clamp(q_target, min=q_min, max=q_max)
  else:
    q_work = q_target

  damping_term = -kd * dq
  tau_raw = kp * (q_work - q_meas) + damping_term
  p_before, a_cu, b_mech = estimate_total_electrical_power_torch(
    tau_raw, dq, ct_scale, winding_r, efficiency=efficiency, idle_power_w=idle_power_w
  )

  if torch.is_tensor(peak_power_w):
    peak_t = peak_power_w.to(dtype=p_before.dtype, device=p_before.device)
    if peak_t.ndim == 1:
      peak_t = peak_t.unsqueeze(-1)
  else:
    peak_t = torch.full_like(p_before, float(peak_power_w))

  budget = torch.clamp(peak_t - float(idle_power_w), min=1e-6)
  disc = torch.clamp(b_mech * b_mech + 4.0 * a_cu * budget, min=0.0)
  alpha_quad = (2.0 * budget) / torch.clamp(b_mech + torch.sqrt(disc), min=1e-12)
  alpha_lin = budget / torch.clamp(b_mech, min=1e-12)
  ones = torch.ones_like(p_before)
  alpha_solved = torch.where(
    a_cu > 1e-12, alpha_quad, torch.where(b_mech > 1e-12, alpha_lin, ones)
  )
  clipped = p_before > peak_t
  alpha = torch.where(
    clipped,
    torch.clamp(alpha_solved * (1.0 - float(safety_margin)), min=0.0, max=1.0),
    ones,
  )
  tau_safe = alpha * tau_raw
  q_power_safe = q_meas + (tau_safe - damping_term) / kp
  q_safe = torch.where(clipped, q_power_safe, q_work)
  p_after, _, _ = estimate_total_electrical_power_torch(
    tau_safe, dq, ct_scale, winding_r, efficiency=efficiency, idle_power_w=idle_power_w
  )
  return q_safe, alpha, p_before, p_after


def compute_power_barrier_cost(
  p_w: torch.Tensor,
  peak_w: torch.Tensor,
  *,
  soft_ratio: float = 0.90,
  barrier_mode: Literal["two_stage", "huber"] = "two_stage",
  over_limit_slope: float = 6.0,
  tail_slope: float = 1.5,
  tail_knee_u: float = 4.0,
  max_cost: float = 40.0,
) -> torch.Tensor:
  """Two-stage 90% / 100% power barrier (aligned 1:1 with Stable_mimic v2).

  - `P <= soft_ratio * peak_w` (e.g. `<= 2,430 W`): cost = `0.0` (zero interior distortion).
  - `soft_ratio * peak_w < P <= peak_w` (`2,430..2,700 W`): smooth quadratic `u^2`, `u in (0, 1]`.
  - `P > peak_w` (`> 2,700 W`): steep ramp `1 + over_limit_slope * (u - 1)` up to `tail_knee_u`,
    then continuous `tail_slope` extension clamped at `max_cost` for critic safety.
  """
  ratio = (p_w / peak_w).squeeze(-1)
  if barrier_mode == "two_stage":
    span = max(1e-6, 1.0 - float(soft_ratio))
    u = ((ratio - float(soft_ratio)) / span).clamp_min(0.0)
    knee = float(tail_knee_u)
    slope = float(over_limit_slope)
    t_slope = float(tail_slope)
    knee_val = 1.0 + slope * (knee - 1.0)
    mid_cost = 1.0 + slope * (u - 1.0)
    tail_cost = knee_val + t_slope * (u - knee)
    cost = torch.where(u <= 1.0, u * u, torch.where(u <= knee, mid_cost, tail_cost))
    return cost.clamp_max(float(max_cost))
  excess = (ratio - float(soft_ratio)).clamp_min(0.0)
  cost = torch.where(excess <= 2.0, torch.square(excess), 4.0 * excess - 4.0)
  return cost.clamp_max(20.0)


@dataclass(kw_only=True)
class PowerLimitedJointPositionActionCfg(JointPositionActionCfg):
  """Opt-in Tiangong 3 hardware-aligned whole-body DC bus power-limited position action.

  Preserves `raw_action` (`self._raw_actions`) untouched so `mdp.last_action` observations
  and exported ONNX policies match `export_in_onnx=False` deployment on `Xmimic_sdk3`.
  """

  peak_power_w: float = TIANGONG3_POWER_PEAK_W
  idle_power_w: float = TIANGONG3_POWER_IDLE_W
  efficiency: float = TIANGONG3_POWER_EFFICIENCY
  winding_resistance_ohm: float = TIANGONG3_POWER_WINDING_R_NOMINAL
  safety_margin: float = 1e-6
  torque_limit_ratio: float = TIANGONG3_POWER_TORQUE_RATIO
  pre_clamp_torque: bool = True
  apply_hard_envelope: bool = True
  ct_scale_by_joint: dict[str, float] | None = None
  hw_effort_by_joint: dict[str, float] | None = None
  window_s: float = 0.05
  alarm_warn_ratio: float = 0.90
  alarm_critical_ratio: float = 3000.0 / 2700.0
  alarm_sustained_ms: float = 100.0

  def __post_init__(self):
    super().__post_init__()
    _positive_finite(self.peak_power_w, "peak_power_w")
    if not math.isfinite(self.idle_power_w) or self.idle_power_w < 0.0:
      raise ValueError(f"idle_power_w must be finite >= 0; got {self.idle_power_w!r}")
    if self.peak_power_w <= self.idle_power_w:
      raise ValueError(
        f"peak_power_w ({self.peak_power_w}) must exceed idle_power_w ({self.idle_power_w})"
      )
    eff = _positive_finite(self.efficiency, "efficiency")
    if eff > 1.0:
      raise ValueError(f"efficiency must be in (0, 1]; got {self.efficiency!r}")
    if (
      not math.isfinite(self.winding_resistance_ohm)
      or self.winding_resistance_ohm < 0.0
    ):
      raise ValueError(
        f"winding_resistance_ohm must be finite >= 0; got {self.winding_resistance_ohm!r}"
      )
    _positive_finite(self.torque_limit_ratio, "torque_limit_ratio")
    _positive_finite(self.window_s, "window_s")

  def build(self, env: ManagerBasedRlEnv) -> PowerLimitedJointPositionAction:
    return PowerLimitedJointPositionAction(self, env)


class PowerLimitedJointPositionAction(JointPositionAction):
  """CUDA-Graph-safe JointPositionAction with 90% pre-torque clamp + 2,700 W power projection.

  Captures true simulated `qfrc_actuator` + `joint_vel` electrical power across every physics
  substep (e.g., 4 x 5 ms = 20 ms per policy step) into an idle-prefilled 50 ms sliding
  window without modifying `EnvFullStepGraph` or `ManagerBasedRlEnv`.
  """

  def __init__(self, cfg: PowerLimitedJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg=cfg, env=env)
    self._power_cfg: PowerLimitedJointPositionActionCfg = cfg
    self._env_ref = env
    self._decimation = max(1, int(env.cfg.decimation))
    self._physics_dt = float(env.physics_dt)
    self._step_dt = float(env.step_dt)

    # Map each controlled joint name -> global MuJoCo ctrl id to fetch nominal kp/kd accurately
    # regardless of regex actuator group ordering.
    name_to_gid: dict[str, int] = {}
    for act in self._entity.actuators:
      gids = act.global_ctrl_ids.tolist()
      for tname, gid in zip(act.target_names, gids, strict=False):
        name_to_gid[tname] = int(gid)
    missing_ctrl = [n for n in self._target_names if n not in name_to_gid]
    if missing_ctrl:
      raise ValueError(f"Actuator ctrl_id lookup missing joints: {missing_ctrl}")
    ctrl_ids = [name_to_gid[n] for n in self._target_names]
    default_gainprm = env.sim.get_default_field("actuator_gainprm")
    default_biasprm = env.sim.get_default_field("actuator_biasprm")
    kp_vec = default_gainprm[ctrl_ids, 0].to(device=self.device, dtype=torch.float32)
    kd_vec = (-default_biasprm[ctrl_ids, 2]).to(device=self.device, dtype=torch.float32)
    self.kp = kp_vec.unsqueeze(0).clone()  # [1, D]
    self.kd = kd_vec.unsqueeze(0).clone()  # [1, D]

    ct_map = (
      dict(cfg.ct_scale_by_joint)
      if cfg.ct_scale_by_joint is not None
      else dict(
        zip(TIANGONG3_29DOF_JOINT_NAMES, TIANGONG3_29DOF_POWER_CT_SCALE, strict=True)
      )
    )
    eff_map = (
      dict(cfg.hw_effort_by_joint)
      if cfg.hw_effort_by_joint is not None
      else dict(
        zip(TIANGONG3_29DOF_JOINT_NAMES, TIANGONG3_29DOF_HW_EFFORT_LIMITS, strict=True)
      )
    )
    missing_ct = [n for n in self._target_names if n not in ct_map]
    if missing_ct:
      raise ValueError(f"power ct_scale missing joints: {missing_ct}")
    missing_eff = [n for n in self._target_names if n not in eff_map]
    if missing_eff:
      raise ValueError(f"hardware effort limits missing joints: {missing_eff}")

    self.ct_scale = torch.tensor(
      [float(ct_map[n]) for n in self._target_names],
      device=self.device,
      dtype=torch.float32,
    ).unsqueeze(0)
    self.hardware_torque_limits = torch.tensor(
      [float(eff_map[n]) for n in self._target_names],
      device=self.device,
      dtype=torch.float32,
    ).unsqueeze(0)
    self.tau_cap = self.hardware_torque_limits * float(cfg.torque_limit_ratio)

    # Per-env electrical parameters (nominal by default; randomized by EventTerm when registered).
    n_envs = self.num_envs
    self.env_peak_power_w = torch.full(
      (n_envs, 1), float(cfg.peak_power_w), device=self.device, dtype=torch.float32
    )
    self.env_winding_r = torch.full(
      (n_envs, 1),
      float(cfg.winding_resistance_ohm),
      device=self.device,
      dtype=torch.float32,
    )

    # Static GPU scratch buffers (invariant data_ptr() for EnvFullStepGraph).
    self.unclamped_targets = torch.zeros_like(self._raw_actions)
    self.onset_q_meas = torch.zeros_like(self._raw_actions)
    self.onset_dq = torch.zeros_like(self._raw_actions)
    self.last_power_alpha = torch.ones(
      (n_envs, 1), device=self.device, dtype=torch.float32
    )
    self.last_pre_clip_power_w = torch.full(
      (n_envs, 1), float(cfg.idle_power_w), device=self.device, dtype=torch.float32
    )
    self.last_post_clip_power_w = torch.full(
      (n_envs, 1), float(cfg.idle_power_w), device=self.device, dtype=torch.float32
    )
    self.step_pre_clip_power_peak_w = torch.full(
      (n_envs, 1), float(cfg.idle_power_w), device=self.device, dtype=torch.float32
    )
    self.step_power_50ms_w = torch.full(
      (n_envs, 1), float(cfg.idle_power_w), device=self.device, dtype=torch.float32
    )

    # Substep-resolution 50 ms sliding window buffer (idle-prefilled to avoid reset artifacts).
    self._substep_window_len = max(
      1, int(round(float(cfg.window_s) / self._physics_dt))
    )
    tail_len = max(0, self._substep_window_len - 1)
    self.substep_power_w = torch.full(
      (n_envs, self._decimation),
      float(cfg.idle_power_w),
      device=self.device,
      dtype=torch.float32,
    )
    self.power_substep_tail = torch.full(
      (n_envs, tail_len),
      float(cfg.idle_power_w),
      device=self.device,
      dtype=torch.float32,
    )

    # Branchless GPU 3-level alarm state (WARN / ALARM / CRITICAL + sustained streak).
    self.power_alarm_streak = torch.zeros(n_envs, device=self.device, dtype=torch.int32)
    self.last_warn_mask = torch.zeros(n_envs, device=self.device, dtype=torch.bool)
    self.last_alarm_mask = torch.zeros(n_envs, device=self.device, dtype=torch.bool)
    self.last_critical_mask = torch.zeros(n_envs, device=self.device, dtype=torch.bool)
    self._sustained_steps = (
      max(
        1, int(round(float(cfg.alarm_sustained_ms) / max(1e-6, self._step_dt * 1000.0)))
      )
      if float(cfg.alarm_sustained_ms) > 0.0
      else 0
    )

    self._substep_cursor: int = 0
    self._step_power_finalized: bool = False

  def _record_substep_slot(self, slot: int) -> None:
    """Record current simulated actuator electrical power into static `substep_power_w[:, slot]`."""
    sel = self._target_sel
    tau_sim = self._entity.data.qfrc_actuator[:, sel]
    dq_sim = self._entity.data.joint_vel[:, sel]
    p_sub, _, _ = estimate_total_electrical_power_torch(
      tau_sim,
      dq_sim,
      self.ct_scale,
      self.env_winding_r,
      efficiency=self._power_cfg.efficiency,
      idle_power_w=self._power_cfg.idle_power_w,
    )
    self.substep_power_w[:, slot].copy_(p_sub.squeeze(-1))

  def process_actions(self, actions: torch.Tensor) -> None:
    """Compute unclamped targets, apply 90% torque + 2,700 W power cap, keep raw_action intact."""
    self._raw_actions.copy_(actions)
    computed = self._raw_actions * self._scale + self._offset
    if self.cfg.clip is not None:
      computed = torch.clamp(
        computed,
        min=self._clip[:, :, 0],
        max=self._clip[:, :, 1],
      )
    self.unclamped_targets.copy_(computed)

    sel = self._target_sel
    q_meas = self._entity.data.joint_pos_biased[:, sel]
    dq = self._entity.data.joint_vel[:, sel]
    self.onset_q_meas.copy_(q_meas)
    self.onset_dq.copy_(dq)

    tau_cap = self.tau_cap if self._power_cfg.pre_clamp_torque else None
    if self._power_cfg.apply_hard_envelope:
      q_safe, alpha, p_before, p_after = clamp_pd_target_by_total_power_torch(
        self.unclamped_targets,
        self.onset_q_meas,
        self.onset_dq,
        self.kp,
        self.kd,
        self.ct_scale,
        self.env_winding_r,
        self.env_peak_power_w,
        idle_power_w=self._power_cfg.idle_power_w,
        efficiency=self._power_cfg.efficiency,
        safety_margin=self._power_cfg.safety_margin,
        tau_cap=tau_cap,
      )
      self._processed_actions.copy_(q_safe)
      self.last_power_alpha.copy_(alpha)
      self.last_pre_clip_power_w.copy_(p_before)
      self.last_post_clip_power_w.copy_(p_after)
    else:
      if tau_cap is not None:
        damping_pos = self.kd * self.onset_dq
        q_work = torch.clamp(
          self.unclamped_targets,
          min=self.onset_q_meas + (damping_pos - tau_cap) / self.kp,
          max=self.onset_q_meas + (damping_pos + tau_cap) / self.kp,
        )
      else:
        q_work = self.unclamped_targets
      tau_raw = self.kp * (q_work - self.onset_q_meas) - self.kd * self.onset_dq
      p_before, _, _ = estimate_total_electrical_power_torch(
        tau_raw,
        self.onset_dq,
        self.ct_scale,
        self.env_winding_r,
        efficiency=self._power_cfg.efficiency,
        idle_power_w=self._power_cfg.idle_power_w,
      )
      self._processed_actions.copy_(q_work)
      self.last_power_alpha.fill_(1.0)
      self.last_pre_clip_power_w.copy_(p_before)
      self.last_post_clip_power_w.copy_(p_before)

    self._substep_cursor = 0
    self._step_power_finalized = False

  def apply_actions(self) -> None:
    """Capture preceding physics substep power (slots 0..decim-2) and write PD position target."""
    if 0 < self._substep_cursor < self._decimation:
      self._record_substep_slot(self._substep_cursor - 1)
    super().apply_actions()
    self._substep_cursor += 1

  def finalize_step_power(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Finalize pre-clip step peak and true substep-resolution 50 ms power once per policy step."""
    if self._step_power_finalized:
      return (
        self.step_pre_clip_power_peak_w,
        self.step_power_50ms_w,
        self.env_peak_power_w,
      )

    sel = self._target_sel
    q_end = self._entity.data.joint_pos_biased[:, sel]
    dq_end = self._entity.data.joint_vel[:, sel]

    # Pre-clip peak power (onset & step-end, bounded by tau_cap for actuator-aligned gradients).
    tau_bound = self.tau_cap
    tau_pre_onset = torch.clamp(
      self.kp * (self.unclamped_targets - self.onset_q_meas) - self.kd * self.onset_dq,
      min=-tau_bound,
      max=tau_bound,
    )
    tau_pre_end = torch.clamp(
      self.kp * (self.unclamped_targets - q_end) - self.kd * dq_end,
      min=-tau_bound,
      max=tau_bound,
    )
    p_pre_onset, _, _ = estimate_total_electrical_power_torch(
      tau_pre_onset,
      self.onset_dq,
      self.ct_scale,
      self.env_winding_r,
      efficiency=self._power_cfg.efficiency,
      idle_power_w=self._power_cfg.idle_power_w,
    )
    p_pre_end, _, _ = estimate_total_electrical_power_torch(
      tau_pre_end,
      dq_end,
      self.ct_scale,
      self.env_winding_r,
      efficiency=self._power_cfg.efficiency,
      idle_power_w=self._power_cfg.idle_power_w,
    )
    torch.maximum(p_pre_onset, p_pre_end, out=self.step_pre_clip_power_peak_w)

    # Executed 50 ms rolling power across all physics substeps (captures pd_gains & effort DR!).
    if self._substep_cursor >= self._decimation:
      self._record_substep_slot(self._decimation - 1)
      tail_len = self.power_substep_tail.shape[1]
      if tail_len > 0:
        all_sub = torch.cat((self.power_substep_tail, self.substep_power_w), dim=1)
        win_means = all_sub.unfold(1, self._substep_window_len, 1).mean(dim=-1)
        p_50ms_flat = win_means.max(dim=-1).values
        self.power_substep_tail.copy_(all_sub[:, -tail_len:])
      else:
        p_50ms_flat = self.substep_power_w.max(dim=-1).values
    else:
      # Fallback for standalone unit tests calling process_actions() without stepping physics.
      tau_exec_onset = torch.clamp(
        self.kp * (self._processed_actions - self.onset_q_meas)
        - self.kd * self.onset_dq,
        min=-tau_bound,
        max=tau_bound,
      )
      tau_exec_end = torch.clamp(
        self.kp * (self._processed_actions - q_end) - self.kd * dq_end,
        min=-tau_bound,
        max=tau_bound,
      )
      p_exec_onset, _, _ = estimate_total_electrical_power_torch(
        tau_exec_onset,
        self.onset_dq,
        self.ct_scale,
        self.env_winding_r,
        efficiency=self._power_cfg.efficiency,
        idle_power_w=self._power_cfg.idle_power_w,
      )
      p_exec_end, _, _ = estimate_total_electrical_power_torch(
        tau_exec_end,
        dq_end,
        self.ct_scale,
        self.env_winding_r,
        efficiency=self._power_cfg.efficiency,
        idle_power_w=self._power_cfg.idle_power_w,
      )
      p_step_avg = 0.5 * (p_exec_onset + p_exec_end)
      self.substep_power_w.copy_(p_step_avg.expand(-1, self._decimation))
      tail_len = self.power_substep_tail.shape[1]
      if tail_len > 0:
        all_sub = torch.cat((self.power_substep_tail, self.substep_power_w), dim=1)
        win_means = all_sub.unfold(1, self._substep_window_len, 1).mean(dim=-1)
        p_50ms_flat = win_means.max(dim=-1).values
        self.power_substep_tail.copy_(all_sub[:, -tail_len:])
      else:
        p_50ms_flat = p_step_avg.squeeze(-1)

    self.step_power_50ms_w.copy_(p_50ms_flat.unsqueeze(-1))

    # Branchless 3-level alarm latches.
    peak_flat = self.env_peak_power_w.squeeze(-1)
    warn_w = peak_flat * float(self._power_cfg.alarm_warn_ratio)
    alarm_w = peak_flat
    crit_w = peak_flat * float(self._power_cfg.alarm_critical_ratio)
    is_warn = p_50ms_flat > warn_w
    is_alarm = p_50ms_flat > alarm_w
    is_crit = p_50ms_flat > crit_w
    next_streak = torch.where(
      is_alarm, self.power_alarm_streak + 1, torch.zeros_like(self.power_alarm_streak)
    )
    self.power_alarm_streak.copy_(next_streak)
    if self._sustained_steps > 0:
      is_crit = is_crit | (self.power_alarm_streak >= self._sustained_steps)
    self.last_warn_mask.copy_(is_warn)
    self.last_alarm_mask.copy_(is_alarm)
    self.last_critical_mask.copy_(is_crit)

    self._step_power_finalized = True
    return (
      self.step_pre_clip_power_peak_w,
      self.step_power_50ms_w,
      self.env_peak_power_w,
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    """Strictly deterministic reset (zero RNG draws; preserves EventTerm DR values)."""
    super().reset(env_ids)
    sel = slice(None) if env_ids is None else env_ids
    if self.power_substep_tail.shape[1] > 0:
      self.power_substep_tail[sel] = float(self._power_cfg.idle_power_w)
    self.substep_power_w[sel] = float(self._power_cfg.idle_power_w)
    self.step_pre_clip_power_peak_w[sel] = float(self._power_cfg.idle_power_w)
    self.step_power_50ms_w[sel] = float(self._power_cfg.idle_power_w)
    self.last_power_alpha[sel] = 1.0
    self.power_alarm_streak[sel] = 0
    self.last_warn_mask[sel] = False
    self.last_alarm_mask[sel] = False
    self.last_critical_mask[sel] = False
    self._substep_cursor = 0
    self._step_power_finalized = False

  def reset_masked(self, reset_mask: torch.Tensor) -> None:
    """Branchless CUDA-Graph-safe reset (zero RNG draws; preserves EventTerm DR values)."""
    mask = reset_mask.to(device=self.device, dtype=torch.bool)
    super().reset_masked(mask)
    mask_2d = mask.unsqueeze(-1)
    idle = float(self._power_cfg.idle_power_w)
    if self.power_substep_tail.shape[1] > 0:
      self.power_substep_tail.masked_fill_(mask_2d, idle)
    self.substep_power_w.masked_fill_(mask_2d, idle)
    self.step_pre_clip_power_peak_w.masked_fill_(mask_2d, idle)
    self.step_power_50ms_w.masked_fill_(mask_2d, idle)
    self.last_power_alpha.masked_fill_(mask_2d, 1.0)
    self.power_alarm_streak.masked_fill_(mask, 0)
    self.last_warn_mask.masked_fill_(mask, False)
    self.last_alarm_mask.masked_fill_(mask, False)
    self.last_critical_mask.masked_fill_(mask, False)


def _randomize_power_limit_params_masked(
  env: ManagerBasedRlEnv,
  reset_mask: torch.Tensor,
  *,
  action_name: str = "joint_pos",
  winding_r_range: tuple[float, float] = TIANGONG3_POWER_WINDING_R_DR_RANGE,
  peak_power_range: tuple[float, float] | None = None,
) -> None:
  """Branchless CUDA-Graph-safe per-episode electrical power DR handler."""
  term = env.action_manager.get_term(action_name)
  if not isinstance(term, PowerLimitedJointPositionAction):
    return
  mask_2d = reset_mask.to(device=env.device, dtype=torch.bool).unsqueeze(-1)
  r_lo, r_hi = float(winding_r_range[0]), float(winding_r_range[1])
  if r_hi > r_lo:
    r_sample = r_lo + (r_hi - r_lo) * torch.rand(
      (env.num_envs, 1), device=env.device, dtype=torch.float32
    )
    torch.where(mask_2d, r_sample, term.env_winding_r, out=term.env_winding_r)
  else:
    term.env_winding_r.masked_fill_(mask_2d, r_lo)
  if peak_power_range is not None:
    p_lo, p_hi = float(peak_power_range[0]), float(peak_power_range[1])
    if p_hi > p_lo:
      p_sample = p_lo + (p_hi - p_lo) * torch.rand(
        (env.num_envs, 1), device=env.device, dtype=torch.float32
      )
      torch.where(mask_2d, p_sample, term.env_peak_power_w, out=term.env_peak_power_w)
    else:
      term.env_peak_power_w.masked_fill_(mask_2d, p_lo)


def randomize_power_limit_params(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | slice | None,
  *,
  action_name: str = "joint_pos",
  winding_r_range: tuple[float, float] = TIANGONG3_POWER_WINDING_R_DR_RANGE,
  peak_power_range: tuple[float, float] | None = None,
) -> None:
  """Reset-mode EventTerm randomizing per-episode winding resistance `R` (and optional peak cap).

  Skipped cleanly when `play=True` (`events={}`), leaving deterministic nominal parameters.
  Carries `_masked_handler` for zero-overhead `EnvFullStepGraph` CUDA Graph compatibility.
  """
  term = env.action_manager.get_term(action_name)
  if not isinstance(term, PowerLimitedJointPositionAction):
    return
  if env_ids is None or isinstance(env_ids, slice):
    n = env.num_envs
    sel: torch.Tensor | slice = slice(None)
  else:
    if env_ids.numel() == 0:
      return
    n = int(env_ids.numel())
    sel = env_ids
  r_lo, r_hi = float(winding_r_range[0]), float(winding_r_range[1])
  if r_hi > r_lo:
    term.env_winding_r[sel] = r_lo + (r_hi - r_lo) * torch.rand(
      (n, 1), device=env.device, dtype=torch.float32
    )
  else:
    term.env_winding_r[sel] = r_lo
  if peak_power_range is not None:
    p_lo, p_hi = float(peak_power_range[0]), float(peak_power_range[1])
    if p_hi > p_lo:
      term.env_peak_power_w[sel] = p_lo + (p_hi - p_lo) * torch.rand(
        (n, 1), device=env.device, dtype=torch.float32
      )
    else:
      term.env_peak_power_w[sel] = p_lo


randomize_power_limit_params._masked_handler = _randomize_power_limit_params_masked  # type: ignore[attr-defined]


class TotalPowerLimitMargin:
  """Two-stage 90% / 100% barrier on pre-clip step-peak DC bus power (onset & step-end)."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self._action_name: str = str(cfg.params.get("action_name", "joint_pos"))
    self._soft_ratio: float = float(cfg.params.get("soft_ratio", 0.90))
    self._barrier_mode: Literal["two_stage", "huber"] = cfg.params.get(
      "barrier_mode", "two_stage"
    )
    self._over_limit_slope: float = float(cfg.params.get("over_limit_slope", 6.0))
    self._tail_slope: float = float(cfg.params.get("tail_slope", 1.5))
    self._tail_knee_u: float = float(cfg.params.get("tail_knee_u", 4.0))
    self._max_cost: float = float(cfg.params.get("max_cost", 40.0))
    term = env.action_manager.get_term(self._action_name)
    if not isinstance(term, PowerLimitedJointPositionAction):
      raise RuntimeError(
        f"TotalPowerLimitMargin requires PowerLimitedJointPositionAction on '{self._action_name}'"
      )
    self._term: PowerLimitedJointPositionAction = term

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    del env_ids

  def reset_masked(self, reset_mask: torch.Tensor) -> None:
    del reset_mask

  def __call__(self, env: ManagerBasedRlEnv, **_kwargs) -> torch.Tensor:
    del env
    p_pre_peak, _, peak_w = self._term.finalize_step_power()
    return compute_power_barrier_cost(
      p_pre_peak,
      peak_w,
      soft_ratio=self._soft_ratio,
      barrier_mode=self._barrier_mode,
      over_limit_slope=self._over_limit_slope,
      tail_slope=self._tail_slope,
      tail_knee_u=self._tail_knee_u,
      max_cost=self._max_cost,
    )


class TotalPower50msMargin:
  """Two-stage 90% / 100% barrier on executed substep-resolution 50 ms DC bus power."""

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    self._action_name: str = str(cfg.params.get("action_name", "joint_pos"))
    self._soft_ratio: float = float(cfg.params.get("soft_ratio", 0.90))
    self._barrier_mode: Literal["two_stage", "huber"] = cfg.params.get(
      "barrier_mode", "two_stage"
    )
    self._over_limit_slope: float = float(cfg.params.get("over_limit_slope", 6.0))
    self._tail_slope: float = float(cfg.params.get("tail_slope", 1.5))
    self._tail_knee_u: float = float(cfg.params.get("tail_knee_u", 4.0))
    self._max_cost: float = float(cfg.params.get("max_cost", 40.0))
    term = env.action_manager.get_term(self._action_name)
    if not isinstance(term, PowerLimitedJointPositionAction):
      raise RuntimeError(
        f"TotalPower50msMargin requires PowerLimitedJointPositionAction on '{self._action_name}'"
      )
    self._term: PowerLimitedJointPositionAction = term

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    del env_ids

  def reset_masked(self, reset_mask: torch.Tensor) -> None:
    del reset_mask

  def __call__(self, env: ManagerBasedRlEnv, **_kwargs) -> torch.Tensor:
    del env
    _, p_50ms, peak_w = self._term.finalize_step_power()
    return compute_power_barrier_cost(
      p_50ms,
      peak_w,
      soft_ratio=self._soft_ratio,
      barrier_mode=self._barrier_mode,
      over_limit_slope=self._over_limit_slope,
      tail_slope=self._tail_slope,
      tail_knee_u=self._tail_knee_u,
      max_cost=self._max_cost,
    )


class PowerPeakAlarmMonitor:
  """Real-robot-aligned 50 ms sliding-window DC bus power monitor with 3-level alarms.

  - `WARN`:     `P_50ms > warn_w` (default `2,430 W` = 90% of `2,700 W`)
  - `ALARM`:    `P_50ms > alarm_w` (default `2,700 W` = Tiangong 3 BMS peak target)
  - `CRITICAL`: `P_50ms > critical_w` (default `3,000 W`) OR sustained `> alarm_w` >= `sustained_ms`
  """

  def __init__(
    self,
    joint_names: list[str] | tuple[str, ...] = TIANGONG3_29DOF_JOINT_NAMES,
    *,
    ct_scale: np.ndarray
    | list[float]
    | tuple[float, ...] = TIANGONG3_29DOF_POWER_CT_SCALE,
    winding_r: float | np.ndarray | list[float] = TIANGONG3_POWER_WINDING_R_NOMINAL,
    efficiency: float = TIANGONG3_POWER_EFFICIENCY,
    idle_power_w: float = TIANGONG3_POWER_IDLE_W,
    warn_w: float = 2430.0,
    alarm_w: float = TIANGONG3_POWER_PEAK_W,
    critical_w: float = 3000.0,
    window_s: float = 0.05,
    dt: float = 0.005,
    sustained_ms: float = 100.0,
    emit_logs: bool = False,
  ) -> None:
    self.joint_names = tuple(str(n) for n in joint_names)
    n = len(self.joint_names)
    if n < 1:
      raise ValueError("joint_names must be non-empty")
    self.ct_scale = np.asarray(ct_scale, dtype=np.float64)
    if (
      self.ct_scale.shape != (n,)
      or not np.isfinite(self.ct_scale).all()
      or np.any(self.ct_scale <= 0.0)
    ):
      raise ValueError(
        f"ct_scale must be finite positive array of shape ({n},); got {self.ct_scale.shape}"
      )
    if isinstance(winding_r, (int, float, np.number)):
      r_val = float(winding_r)
      if not math.isfinite(r_val) or r_val < 0.0:
        raise ValueError(f"winding_r must be finite >= 0; got {winding_r!r}")
      self.winding_r = np.full(n, r_val, dtype=np.float64)
    else:
      self.winding_r = np.asarray(winding_r, dtype=np.float64)
      if (
        self.winding_r.shape != (n,)
        or not np.isfinite(self.winding_r).all()
        or np.any(self.winding_r < 0.0)
      ):
        raise ValueError(
          f"winding_r must be finite non-negative array of shape ({n},); got {self.winding_r.shape}"
        )
    self.efficiency = _positive_finite(efficiency, "efficiency")
    if self.efficiency > 1.0:
      raise ValueError(f"efficiency must be in (0, 1]; got {efficiency!r}")
    self.idle_power_w = float(idle_power_w)
    if not math.isfinite(self.idle_power_w) or self.idle_power_w < 0.0:
      raise ValueError(f"idle_power_w must be finite >= 0; got {idle_power_w!r}")
    self.warn_w = _positive_finite(warn_w, "warn_w")
    self.alarm_w = _positive_finite(alarm_w, "alarm_w")
    self.critical_w = _positive_finite(critical_w, "critical_w")
    if not (self.warn_w <= self.alarm_w <= self.critical_w):
      raise ValueError(
        f"Alarm thresholds must satisfy warn <= alarm <= critical: "
        f"{self.warn_w}, {self.alarm_w}, {self.critical_w}"
      )
    self.dt = _positive_finite(dt, "dt")
    win_s = _positive_finite(window_s, "window_s")
    self.window_steps = max(1, int(round(win_s / self.dt)))
    self.sustained_ms = float(sustained_ms)
    if not math.isfinite(self.sustained_ms) or self.sustained_ms < 0.0:
      raise ValueError(f"sustained_ms must be finite >= 0; got {sustained_ms!r}")
    self.emit_logs = bool(emit_logs)
    self.reset()

  def reset(self) -> None:
    self._buf = np.full(self.window_steps, self.idle_power_w, dtype=np.float64)
    self._idx = 0
    self.steps = 0
    self.max_inst_w = 0.0
    self.max_50ms_w = 0.0
    self.max_50ms_t_s = 0.0
    self.warn_steps = 0
    self.alarm_steps = 0
    self.critical_steps = 0
    self._active_alarm_steps = 0
    self._active_event: dict | None = None
    self._active_peak_50ms_w = 0.0
    self._active_peak_inst_w = 0.0
    self.events: list[dict] = []

  def _top3_joints(self, tau: np.ndarray, dq: np.ndarray) -> list[dict]:
    p_mech = np.maximum(0.0, tau * dq) / self.efficiency
    curr = tau / self.ct_scale
    p_cu = (curr * curr) * self.winding_r
    p_j = p_mech + p_cu
    top_idx = np.argsort(p_j)[::-1][:3]
    return [
      {
        "joint": self.joint_names[int(j)],
        "power_w": round(float(p_j[int(j)]), 1),
        "current_a": round(float(abs(curr[int(j)])), 1),
      }
      for j in top_idx
    ]

  def step(self, t_s: float, tau: np.ndarray, dq: np.ndarray) -> dict:
    n = len(self.joint_names)
    tau_a = np.asarray(tau, dtype=np.float64).reshape(-1)
    dq_a = np.asarray(dq, dtype=np.float64).reshape(-1)
    if tau_a.shape != (n,) or dq_a.shape != (n,):
      raise ValueError(
        f"Expected tau and dq of shape ({n},); got tau={tau_a.shape}, dq={dq_a.shape}"
      )
    p_tot, p_cu, p_mech = estimate_total_electrical_power_numpy(
      tau_a,
      dq_a,
      ct_scale=self.ct_scale,
      winding_r=self.winding_r,
      efficiency=self.efficiency,
      idle_power_w=self.idle_power_w,
    )
    p_inst = float(p_tot.item())
    self._buf[self._idx] = p_inst
    self._idx = (self._idx + 1) % self.window_steps
    p_50ms = float(np.sum(self._buf)) / float(self.window_steps)

    self.steps += 1
    if p_inst > self.max_inst_w:
      self.max_inst_w = p_inst
    if p_50ms > self.max_50ms_w:
      self.max_50ms_w = p_50ms
      self.max_50ms_t_s = float(t_s)

    level = "OK"
    if p_50ms > self.warn_w:
      self.warn_steps += 1
      level = "WARN"
    if p_50ms > self.alarm_w:
      self.alarm_steps += 1
      self._active_alarm_steps += 1
      dur_ms = self._active_alarm_steps * self.dt * 1000.0
      is_crit = (p_50ms > self.critical_w) or (
        self.sustained_ms > 0.0 and dur_ms + 1e-9 >= self.sustained_ms
      )
      level = "CRITICAL" if is_crit else "ALARM"
      if is_crit:
        self.critical_steps += 1
      if self._active_event is None:
        self._active_peak_50ms_w = p_50ms
        self._active_peak_inst_w = p_inst
        self._active_event = {
          "level": level,
          "t_start_s": round(float(t_s), 4),
          "t_end_s": round(float(t_s), 4),
          "duration_ms": round(dur_ms, 1),
          "peak_50ms_w": round(p_50ms, 1),
          "peak_inst_w": round(p_inst, 1),
          "top3_joints": self._top3_joints(tau_a, dq_a),
        }
        self.events.append(self._active_event)
        if self.emit_logs:
          top_s = ", ".join(
            f"{j['joint']}={j['power_w']}W/{j['current_a']}A"
            for j in self._active_event["top3_joints"]
          )
          print(
            f"[POWER {level}] t={t_s:.3f}s P_50ms={p_50ms:.0f}W "
            f"(inst={p_inst:.0f}W > {self.alarm_w:.0f}W) | {top_s}",
            flush=True,
          )
      else:
        ev = self._active_event
        ev["t_end_s"] = round(float(t_s), 4)
        ev["duration_ms"] = round(dur_ms, 1)
        if level == "CRITICAL" and ev["level"] != "CRITICAL":
          ev["level"] = "CRITICAL"
          if self.emit_logs:
            print(
              f"[POWER CRITICAL] t={t_s:.3f}s P_50ms={p_50ms:.0f}W dur={dur_ms:.1f}ms",
              flush=True,
            )
        if p_50ms > self._active_peak_50ms_w:
          self._active_peak_50ms_w = p_50ms
          ev["peak_50ms_w"] = round(p_50ms, 1)
          ev["top3_joints"] = self._top3_joints(tau_a, dq_a)
        if p_inst > self._active_peak_inst_w:
          self._active_peak_inst_w = p_inst
          ev["peak_inst_w"] = round(p_inst, 1)
    else:
      self._active_alarm_steps = 0
      self._active_event = None
      self._active_peak_50ms_w = 0.0
      self._active_peak_inst_w = 0.0

    return {
      "t_s": float(t_s),
      "level": level,
      "p_inst_w": p_inst,
      "p_50ms_w": p_50ms,
      "p_copper_w": float(p_cu.item()),
      "p_mech_w": float(p_mech.item()),
    }

  def summary(self) -> dict:
    return {
      "steps": self.steps,
      "warn_w": self.warn_w,
      "alarm_w": self.alarm_w,
      "critical_w": self.critical_w,
      "max_inst_w": round(self.max_inst_w, 1),
      "max_50ms_w": round(self.max_50ms_w, 1),
      "max_50ms_t_s": round(self.max_50ms_t_s, 4),
      "warn_steps": self.warn_steps,
      "alarm_steps": self.alarm_steps,
      "critical_steps": self.critical_steps,
      "alarm_duration_ms": round(self.alarm_steps * self.dt * 1000.0, 1),
      "alarm_triggered": self.alarm_steps > 0,
      "critical_triggered": self.critical_steps > 0,
      "num_alarm_events": len(self.events),
      "events": list(self.events),
    }
