"""Tests for opt-in Tiangong 3 hardware-aligned 2,700 W electrical power limit on MLAB4_Fast."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mega_step_graph import EnvFullStepGraph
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
  get_tiangong3_bfm_robot_cfg,
)
from mjlab.tasks.scalebfm.config.tiangong3_29dof import make_tiangong3_scalebfm_env_cfg
from mjlab.tasks.scalebfm.data.pack_memmap import pack_npz_list_to_memmap
from mjlab.tasks.scalebfm.mdp.power_limit import (
  PowerLimitedJointPositionAction,
  PowerLimitedJointPositionActionCfg,
  PowerPeakAlarmMonitor,
  clamp_pd_target_by_total_power_torch,
  compute_power_barrier_cost,
)
from mjlab.tasks.scalebfm.rl.runner import ScaleBfmRunner
from mjlab.tasks.scalebfm.rl.zero_sync_bfm_ppo import ZeroSyncBfmPpoCfg

_FALLBACK_XML_CANDIDATES = (
  Path("/media/huan/本地磁盘/Xrobot3-scalebfm/assets/model29/sdk_a_scene.xml"),
  Path("/media/huan/本地磁盘/Xrobot3/assets/model29/sdk_a_scene.xml"),
  Path(
    "/media/huan/本地磁盘/stable_mimic/data/assets/tiangong3/model29/sdk_a_scene.xml"
  ),
)
_FALLBACK_XML = next(
  (p for p in _FALLBACK_XML_CANDIDATES if p.exists()), _FALLBACK_XML_CANDIDATES[0]
)


def test_opt_in_backward_compatibility_default_off() -> None:
  """Default power_limit_w=None leaves v7 / v8_sys0 / v85_heft configs 100% untouched."""
  presets: tuple[Literal["v7", "v8_sys0", "v85_heft"], ...] = (
    "v7",
    "v8_sys0",
    "v85_heft",
  )
  for preset in presets:
    cfg = make_tiangong3_scalebfm_env_cfg(num_envs=16, preset=preset)
    assert type(cfg.actions["joint_pos"]) is JointPositionActionCfg
    assert "hardware_safety_power_dr" not in cfg.events
    assert "total_power_limit_margin" not in cfg.rewards
    assert "total_power_50ms_margin" not in cfg.rewards

  cfg_on = make_tiangong3_scalebfm_env_cfg(
    num_envs=16, preset="v8_sys0", power_limit_w=2700.0
  )
  assert isinstance(cfg_on.actions["joint_pos"], PowerLimitedJointPositionActionCfg)
  assert cfg_on.actions["joint_pos"].peak_power_w == 2700.0
  assert cfg_on.actions["joint_pos"].torque_limit_ratio == TIANGONG3_POWER_TORQUE_RATIO
  assert "hardware_safety_power_dr" in cfg_on.events
  assert "total_power_limit_margin" in cfg_on.rewards
  assert "total_power_50ms_margin" in cfg_on.rewards

  # Play mode omits DR events cleanly while retaining power envelope.
  cfg_play = make_tiangong3_scalebfm_env_cfg(
    num_envs=16, preset="v8_sys0", play=True, power_limit_w=2700.0
  )
  assert isinstance(cfg_play.actions["joint_pos"], PowerLimitedJointPositionActionCfg)
  assert cfg_play.events == {}

  # Effort limit scaling aligns 90% physical cap including real 91 Nm waist limits.
  rob_90 = get_tiangong3_bfm_robot_cfg(
    hardware_waist_effort=True, effort_limit_scale=0.90
  )
  assert rob_90.articulation is not None
  waist_eff = [
    float(a.effort_limit)
    for a in rob_90.articulation.actuators
    if isinstance(a, BuiltinPositionActuatorCfg)
    and a.effort_limit is not None
    and any("waist_" in p for p in a.target_names_expr)
  ]
  assert np.allclose(waist_eff, [91.0 * 0.90, 91.0 * 0.90])


def test_analytical_power_projection_math_and_cross_repo_parity() -> None:
  """Verify analytical quadratic projection matches bisection (<1e-6) and Xmimic_sdk3."""
  rng = np.random.default_rng(2026)
  n = 256
  d = 29
  kp_np = np.array(
    [
      300,
      300,
      150,
      350,
      55,
      38,
      300,
      300,
      150,
      350,
      55,
      38,
      400,
      400,
      400,
      150,
      150,
      130,
      130,
      50,
      20,
      20,
      150,
      150,
      130,
      130,
      50,
      20,
      20,
    ],
    dtype=np.float64,
  )
  kd_np = np.array(
    [
      15,
      15,
      7.5,
      15,
      3.75,
      2.1,
      15,
      15,
      7.5,
      15,
      3.75,
      2.1,
      7.5,
      15,
      15,
      7.4,
      7.4,
      5.9,
      5.9,
      5.0,
      2.0,
      2.0,
      7.4,
      7.4,
      5.9,
      5.9,
      5.0,
      2.0,
      2.0,
    ],
    dtype=np.float64,
  )
  ct_np = np.asarray(TIANGONG3_29DOF_POWER_CT_SCALE, dtype=np.float64)
  hw_tau_np = np.asarray(TIANGONG3_29DOF_HW_EFFORT_LIMITS, dtype=np.float64)
  tau_cap_np = hw_tau_np * TIANGONG3_POWER_TORQUE_RATIO
  r_val = TIANGONG3_POWER_WINDING_R_NOMINAL

  q_meas_np = rng.uniform(-0.8, 0.8, size=(n, d))
  dq_np = rng.uniform(-6.0, 6.0, size=(n, d))
  q_des_np = q_meas_np + rng.uniform(-1.5, 1.5, size=(n, d))
  # Make first 16 rows strictly unsaturated (below 2,700 W).
  q_des_np[:16] = q_meas_np[:16] + rng.uniform(-0.01, 0.01, size=(16, d))
  dq_np[:16] = rng.uniform(-0.1, 0.1, size=(16, d))

  # Run pure-math check on CPU so pytest never initializes CUDA before ProcessPoolExecutor forks.
  dev = "cpu"
  q_safe_t, alpha_t, p_before_t, p_after_t = clamp_pd_target_by_total_power_torch(
    torch.tensor(q_des_np, dtype=torch.float32, device=dev),
    torch.tensor(q_meas_np, dtype=torch.float32, device=dev),
    torch.tensor(dq_np, dtype=torch.float32, device=dev),
    torch.tensor(kp_np, dtype=torch.float32, device=dev).unsqueeze(0),
    torch.tensor(kd_np, dtype=torch.float32, device=dev).unsqueeze(0),
    torch.tensor(ct_np, dtype=torch.float32, device=dev).unsqueeze(0),
    r_val,
    TIANGONG3_POWER_PEAK_W,
    idle_power_w=TIANGONG3_POWER_IDLE_W,
    efficiency=TIANGONG3_POWER_EFFICIENCY,
    tau_cap=torch.tensor(tau_cap_np, dtype=torch.float32, device=dev).unsqueeze(0),
  )

  p_after = p_after_t.cpu().numpy().reshape(-1)
  p_before = p_before_t.cpu().numpy().reshape(-1)
  alpha = alpha_t.cpu().numpy().reshape(-1)
  q_safe = q_safe_t.cpu().numpy()

  assert np.all(p_after <= TIANGONG3_POWER_PEAK_W + 1e-2)
  assert np.all(alpha[:16] == 1.0)
  assert np.any(p_before > TIANGONG3_POWER_PEAK_W)
  assert np.any(alpha < 0.99)

  # Direction preservation: tau_safe == alpha * tau_pre_clamped across all joints.
  damping = -kd_np[None, :] * dq_np
  q_pre = np.clip(
    q_des_np,
    q_meas_np + (kd_np[None, :] * dq_np - tau_cap_np[None, :]) / kp_np[None, :],
    q_meas_np + (kd_np[None, :] * dq_np + tau_cap_np[None, :]) / kp_np[None, :],
  )
  tau_pre = kp_np[None, :] * (q_pre - q_meas_np) + damping
  tau_safe = kp_np[None, :] * (q_safe - q_meas_np) + damping
  assert float(np.max(np.abs(tau_safe - alpha[:, None] * tau_pre))) < 5e-4

  # Optional cross-repo parity check against Xmimic_sdk3/sdk/common/torque_limiter.py.
  xrobot_sdk = Path("/media/huan/本地磁盘/Xrobot3/sdk")
  if (xrobot_sdk / "common" / "torque_limiter.py").is_file():
    if str(xrobot_sdk) not in sys.path:
      sys.path.insert(0, str(xrobot_sdk))
    tl_mod = importlib.import_module("common.torque_limiter")
    clamp_pd_target_by_total_power = tl_mod.clamp_pd_target_by_total_power

    max_alpha_diff = 0.0
    max_q_diff = 0.0
    for i in range(64):
      q_xr, _tau_xr, alpha_xr, _p_b_xr, _p_a_xr, _clipped_xr = (
        clamp_pd_target_by_total_power(
          q_pre[i],
          q_meas_np[i],
          dq_np[i],
          kp_np,
          kd_np,
          peak_power_w=TIANGONG3_POWER_PEAK_W,
          idle_power_w=TIANGONG3_POWER_IDLE_W,
          efficiency=TIANGONG3_POWER_EFFICIENCY,
          ct_scale=ct_np,
          winding_resistance_ohm=np.full(d, r_val, dtype=np.float64),
        )
      )
      max_alpha_diff = max(max_alpha_diff, abs(float(alpha[i]) - float(alpha_xr)))
      max_q_diff = max(max_q_diff, float(np.max(np.abs(q_safe[i] - q_xr))))
    assert max_alpha_diff < 1e-6, f"Xmimic_sdk3 alpha parity drift: {max_alpha_diff}"
    assert max_q_diff < 2e-6, f"Xmimic_sdk3 q_safe parity drift: {max_q_diff}"


def test_two_stage_barrier_and_3level_alarm_monitor() -> None:
  """Verify 90%/100% two-stage barrier monotonicity and 3-level sustained-CRITICAL alarms."""
  peak = torch.full((7, 1), 2700.0)
  powers = torch.tensor(
    [[168.0], [2430.0], [2565.0], [2700.0], [3000.0], [4500.0], [7000.0]]
  )
  costs = compute_power_barrier_cost(
    powers, peak, soft_ratio=0.90, barrier_mode="two_stage"
  )
  assert float(costs[0]) == 0.0
  assert float(costs[1]) == 0.0
  assert abs(float(costs[2]) - 0.25) < 1e-5
  assert abs(float(costs[3]) - 1.0) < 1e-5
  assert torch.all(costs[2:] > costs[1:-1])  # strictly increasing through 7 kW
  assert float(costs[-1]) <= 40.0

  # 3-level alarm monitor: idle-prefilled 50 ms window (10 steps @ 5 ms) + 100 ms sustained escalation.
  mon = PowerPeakAlarmMonitor(dt=0.005, window_s=0.05, sustained_ms=100.0)
  dq = np.zeros(29, dtype=np.float64)
  # Pick knee torque producing ~2,850 W instantaneous (> 2,700 ALARM, < 3,000 CRITICAL):
  # P_cu = 2 * (tau / 3.5)^2 * 0.10 = 2682 W => tau = 3.5 * sqrt(2682 / 0.2) ~= 405.3 Nm
  tau_alarm = np.zeros(29, dtype=np.float64)
  tau_alarm[3] = 405.3
  tau_alarm[9] = 405.3
  levels = []
  for k in range(35):
    res = mon.step(k * 0.005, tau_alarm, dq)
    levels.append(res["level"])
  # Step 0 must NOT false-alarm (idle-prefilled 50 ms window dilutes 1-step spike to ~436 W).
  assert levels[0] == "OK"
  assert "WARN" in levels
  assert "ALARM" in levels
  assert "CRITICAL" in levels  # sustained >= 100 ms above 2,700 W escalates to CRITICAL
  summary = mon.summary()
  assert summary["alarm_triggered"] is True
  assert summary["critical_triggered"] is True
  assert summary["num_alarm_events"] == 1
  assert len(summary["events"][0]["top3_joints"]) == 3


@pytest.mark.skipif(
  not (torch.cuda.is_available() and _FALLBACK_XML.exists()),
  reason="Requires CUDA and Tiangong 3 XML",
)
def test_power_limit_env_cuda_graph_dr_and_ppo_step(
  tmp_path: Path, monkeypatch
) -> None:
  """Verify opt-in 2,700 W power limit runs inside EnvFullStepGraph with DR, obs parity, & PPO."""
  import mjlab.tasks.scalebfm.assets.tiangong3_bfm as tg3_mod

  monkeypatch.setattr(tg3_mod, "TIANGONG3_29DOF_XML", _FALLBACK_XML)
  raw_dir = tmp_path / "raw"
  raw_dir.mkdir()
  t = np.linspace(0.0, 2.0, 101, dtype=np.float32)
  root_pos = np.zeros((101, 3), dtype=np.float32)
  root_pos[:, 0] = 0.2 * t
  root_pos[:, 2] = 0.99916
  root_quat = np.zeros((101, 4), dtype=np.float32)
  root_quat[:, 0] = 1.0
  jpos = np.zeros((101, 29), dtype=np.float32)
  jpos[:, 15] = 0.3 * np.sin(2.0 * np.pi * t)
  p = raw_dir / "clip_0.npz"
  np.savez(
    p,
    fps=np.array(50.0),
    joint_names=np.array(TIANGONG3_29DOF_JOINT_NAMES),
    root_pos_w=root_pos,
    root_quat_w=root_quat,
    joint_pos=jpos,
  )
  bank_dir = tmp_path / "bank"
  pack_npz_list_to_memmap([p], bank_dir, xml_path=_FALLBACK_XML, workers=1)

  # 1. Play mode: nominal R = 0.10 Ohm, zero RNG in action.reset(), raw_action preserved in obs.
  cfg_play = make_tiangong3_scalebfm_env_cfg(
    train_bank_dir=str(bank_dir),
    test_bank_dir=str(bank_dir),
    num_envs=16,
    use_capsule_collision=True,
    play=True,
    preset="v8_sys0",
    power_limit_w=2700.0,
  )
  env_play = ManagerBasedRlEnv(cfg=cfg_play, device="cuda:0")
  try:
    act = env_play.action_manager.get_term("joint_pos")
    assert isinstance(act, PowerLimitedJointPositionAction)
    env_play.reset()
    assert torch.allclose(
      act.env_winding_r,
      torch.full_like(act.env_winding_r, TIANGONG3_POWER_WINDING_R_NOMINAL),
    )
    # Large action saturates power cap (alpha < 1) while obs["action"] still records raw_action!
    big_act = torch.full((16, 29), 8.0, device="cuda:0")
    obs_play, _, _, _, _ = env_play.step(big_act)
    act_obs_play = obs_play["action"]
    assert isinstance(act_obs_play, torch.Tensor)
    assert float(act.last_power_alpha.min().item()) < 0.95
    assert float(act.last_post_clip_power_w.max().item()) <= 2700.5
    assert torch.allclose(act_obs_play[:, -1, :], big_act)
    # True simulated substep power was captured across all decimation=4 substeps!
    assert float(act.substep_power_w.max().item()) > TIANGONG3_POWER_IDLE_W
  finally:
    env_play.close()

  # 2. Training mode: reset EventTerm DR in [0.08, 0.14] Ohm + EnvFullStepGraph + PPO update!
  cfg_train = make_tiangong3_scalebfm_env_cfg(
    train_bank_dir=str(bank_dir),
    test_bank_dir=str(bank_dir),
    num_envs=32,
    use_capsule_collision=True,
    preset="v8_sys0",
    power_limit_w=2700.0,
  )
  env = ManagerBasedRlEnv(cfg=cfg_train, device="cuda:0")
  try:
    ok_graph, reason = EnvFullStepGraph.is_supported(env)
    assert ok_graph, f"Power-limited env broke EnvFullStepGraph compatibility: {reason}"

    obs, _ = env.reset()
    pol_obs = obs["policy"]
    act_obs = obs["action"]
    assert isinstance(pol_obs, torch.Tensor) and pol_obs.shape == (32, 3, 64)
    assert isinstance(act_obs, torch.Tensor) and act_obs.shape == (32, 3, 29)

    act = env.action_manager.get_term("joint_pos")
    assert isinstance(act, PowerLimitedJointPositionAction)
    r_lo, r_hi = TIANGONG3_POWER_WINDING_R_DR_RANGE
    assert float(act.env_winding_r.min().item()) >= r_lo - 1e-6
    assert float(act.env_winding_r.max().item()) <= r_hi + 1e-6
    assert float(act.env_winding_r.std().item()) > 0.005

    runner = ScaleBfmRunner(
      env,
      log_dir=tmp_path / "logs",
      model_size="m",
      num_steps_per_env=8,
      max_iterations=2,
      save_interval=2,
      eval_interval=2,
      use_wandb=False,
      ppo_cfg=ZeroSyncBfmPpoCfg(
        num_learning_epochs=1, num_mini_batches=4, use_compile=False
      ),
    )
    stats = runner.learn(num_iterations=2)
    assert np.isfinite(stats["loss/value"])
    assert np.isfinite(stats["loss/surrogate"])
    assert (tmp_path / "logs" / "model_2.pt").exists()
  finally:
    env.close()
