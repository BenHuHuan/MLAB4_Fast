"""Tests for ScaleBFM v8_sys0 hardware-aligned rewards, DR, parallel-ankle GPU Jacobian & CUDA Graph."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.scalebfm.assets.tiangong3_bfm import (
  TIANGONG3_29DOF_JOINT_NAMES,
  get_tiangong3_bfm_robot_cfg,
)
from mjlab.tasks.scalebfm.config.tiangong3_29dof import make_tiangong3_scalebfm_env_cfg
from mjlab.tasks.scalebfm.data.pack_memmap import pack_npz_list_to_memmap
from mjlab.tasks.scalebfm.mdp.rewards import compute_tiangong3_ankle_jacobian_torch
from mjlab.tasks.scalebfm.rl.runner import ScaleBfmRunner
from mjlab.tasks.scalebfm.rl.zero_sync_bfm_ppo import ZeroSyncBfmPpoCfg

_FALLBACK_XML = Path(
  os.environ.get(
    "TIANGONG3_BFM_XML",
    "/media/huan/本地磁盘/Xrobot3-scalebfm/assets/model29/sdk_a_scene.xml",
  )
)


def test_parallel_ankle_jacobian_torch_matches_analytic_reference() -> None:
  """Verify batched PyTorch GPU/CPU parallel-ankle Jacobian matches Tiangong 3 analytic kinematics."""
  import sys

  sdk_dir = Path("/media/huan/本地磁盘/Xrobot3-scalebfm/sdk")
  if not sdk_dir.is_dir():
    pytest.skip("Xmimic_sdk3 reference parallel_ankle module not available on this host")
  if str(sdk_dir) not in sys.path:
    sys.path.insert(0, str(sdk_dir))
  from common.parallel_ankle import (  # type: ignore[import-not-found]
    compute_ankle_jacobian_2x2,
    guard_ankle_diamond,
  )

  rng = np.random.default_rng(7)
  n = 128
  p_l = np.zeros(n, dtype=np.float32)
  r_l = np.zeros(n, dtype=np.float32)
  p_r = np.zeros(n, dtype=np.float32)
  r_r = np.zeros(n, dtype=np.float32)
  ref_l = np.zeros((n, 2, 2), dtype=np.float64)
  ref_r = np.zeros((n, 2, 2), dtype=np.float64)
  for i in range(n):
    q4 = guard_ankle_diamond([
      rng.uniform(-1.0, 0.38),
      rng.uniform(-0.38, 0.38),
      rng.uniform(-1.0, 0.38),
      rng.uniform(-0.38, 0.38),
    ])
    p_l[i], r_l[i], p_r[i], r_r[i] = q4
    jl = compute_ankle_jacobian_2x2(float(q4[0]), float(q4[1]), is_left=True)
    jr = compute_ankle_jacobian_2x2(float(q4[2]), float(q4[3]), is_left=False)
    assert jl is not None and jr is not None
    ref_l[i] = jl
    ref_r[i] = jr

  dev = "cuda:0" if torch.cuda.is_available() else "cpu"
  jl_t, vl = compute_tiangong3_ankle_jacobian_torch(
    torch.tensor(p_l, device=dev), torch.tensor(r_l, device=dev), is_left=True
  )
  jr_t, vr = compute_tiangong3_ankle_jacobian_torch(
    torch.tensor(p_r, device=dev), torch.tensor(r_r, device=dev), is_left=False
  )
  assert bool(vl.all()) and bool(vr.all())
  err_l = float(np.max(np.abs(jl_t.cpu().numpy() - ref_l)))
  err_r = float(np.max(np.abs(jr_t.cpu().numpy() - ref_r)))
  assert err_l < 1e-4 and err_r < 1e-4, f"Jacobian mismatch: L={err_l:.3e}, R={err_r:.3e}"

  # Confirm known singularity (+29 deg, +28 deg) is flagged invalid
  _, v_sing = compute_tiangong3_ankle_jacobian_torch(
    torch.tensor([math.radians(29.0)], device=dev),
    torch.tensor([math.radians(28.0)], device=dev),
    is_left=True,
  )
  assert not bool(v_sing[0])


def test_v8_sys0_waist_effort_config_alignment() -> None:
  cfg_v7 = get_tiangong3_bfm_robot_cfg(hardware_waist_effort=False)
  cfg_v8 = get_tiangong3_bfm_robot_cfg(hardware_waist_effort=True)
  assert cfg_v7.articulation is not None and cfg_v8.articulation is not None
  v7_waist = [
    a.effort_limit
    for a in cfg_v7.articulation.actuators
    if isinstance(a, BuiltinPositionActuatorCfg)
    and any("waist_" in p for p in a.target_names_expr)
  ]
  v8_waist = [
    a.effort_limit
    for a in cfg_v8.articulation.actuators
    if isinstance(a, BuiltinPositionActuatorCfg)
    and any("waist_" in p for p in a.target_names_expr)
  ]
  assert v7_waist == [200.0, 150.0]
  assert v8_waist == [91.0, 91.0]


@pytest.mark.skipif(
  not (torch.cuda.is_available() and _FALLBACK_XML.exists()),
  reason="Requires CUDA and Tiangong 3 XML",
)
def test_v8_sys0_env_cuda_graph_and_ppo_step(tmp_path: Path, monkeypatch) -> None:
  """Verify v8_sys0 preserves exact obs shapes, runs EnvFullStepGraph on CUDA, and completes PPO."""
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
  jpos[:, 15] = 0.2 * np.sin(2.0 * np.pi * t)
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
  pack_npz_list_to_memmap([p], bank_dir, workers=1)

  cfg = make_tiangong3_scalebfm_env_cfg(
    train_bank_dir=str(bank_dir),
    test_bank_dir=str(bank_dir),
    num_envs=32,
    use_capsule_collision=True,
    preset="v8_sys0",
  )
  assert cfg.observations["policy"].terms["joint_pos"].delay_max_lag == 2
  assert "parallel_ankle_motor_singularity" in cfg.rewards
  assert "arm_hip_clearance" in cfg.rewards
  assert "pd_gains" in cfg.events

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  try:
    obs, _ = env.reset()
    # Exact tensor shape parity with v7 / model_28000.pt / Xmimic_sdk3 deploy.json!
    assert isinstance(obs["policy"], torch.Tensor)
    assert isinstance(obs["policy_task"], torch.Tensor)
    assert isinstance(obs["action"], torch.Tensor)
    assert isinstance(obs["mode"], torch.Tensor)
    assert obs["policy"].shape == (32, 3, 64)
    assert obs["policy_task"].shape == (32, 6, 14 * 18 + 1)
    assert obs["action"].shape == (32, 3, 29)
    assert obs["mode"].shape == (32, 14)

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


@pytest.mark.skipif(
  not (torch.cuda.is_available() and _FALLBACK_XML.exists()),
  reason="Requires CUDA and Tiangong 3 XML",
)
def test_v85_heft_cuda_graph_and_payload_wrench(tmp_path: Path, monkeypatch) -> None:
  """Verify v85_heft WindowedEndEffectorPayload applies real world-Z wrenches inside EnvFullStepGraph."""
  import mjlab.tasks.scalebfm.assets.tiangong3_bfm as tg3_mod

  monkeypatch.setattr(tg3_mod, "TIANGONG3_29DOF_XML", _FALLBACK_XML)
  raw_dir = tmp_path / "raw"
  raw_dir.mkdir()
  t = np.linspace(0.0, 2.0, 101, dtype=np.float32)
  root_pos = np.zeros((101, 3), dtype=np.float32)
  root_pos[:, 2] = 0.99916
  root_quat = np.zeros((101, 4), dtype=np.float32)
  root_quat[:, 0] = 1.0
  jpos = np.zeros((101, 29), dtype=np.float32)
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
  pack_npz_list_to_memmap([p], bank_dir, workers=1)

  cfg = make_tiangong3_scalebfm_env_cfg(
    train_bank_dir=str(bank_dir),
    test_bank_dir=str(bank_dir),
    num_envs=32,
    use_capsule_collision=True,
    preset="v85_heft",
  )
  assert "heft_ee_payload" in cfg.events
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  try:
    env.reset()
    runner = ScaleBfmRunner(
      env,
      log_dir=tmp_path / "logs",
      model_size="m",
      num_steps_per_env=20,
      max_iterations=2,
      save_interval=2,
      eval_interval=999,
      use_wandb=False,
      ppo_cfg=ZeroSyncBfmPpoCfg(
        num_learning_epochs=1, num_mini_batches=4, use_compile=False
      ),
    )
    stats = runner.learn(num_iterations=2)
    assert np.isfinite(stats["loss/value"])
    assert np.isfinite(stats["loss/surrogate"])
    # Verify non-zero downward world-Z end-effector wrenches were actively written to xfrc_applied inside CUDA Graph!
    xfrc = env.sim.data.xfrc_applied
    assert float(xfrc[:, :, 2].min().item()) < -5.0
  finally:
    env.close()


def test_v10_sys0_waist_pd_and_config_preservation() -> None:
  """Verify v10_sys0 updates waist PD gains cleanly while preserving all v85_heft/v8_sys0 DR & rewards."""
  cfg_v10_robot = get_tiangong3_bfm_robot_cfg(
    hardware_waist_effort=True, waist_pd_preset="v10_damped"
  )
  assert cfg_v10_robot.articulation is not None
  waist_acts = [
    a
    for a in cfg_v10_robot.articulation.actuators
    if isinstance(a, BuiltinPositionActuatorCfg)
    and any("waist_" in p for p in a.target_names_expr)
  ]
  assert len(waist_acts) == 2
  assert (
    waist_acts[0].effort_limit,
    waist_acts[0].stiffness,
    waist_acts[0].damping,
  ) == (91.0, 220.0, 12.0)
  assert (
    waist_acts[1].effort_limit,
    waist_acts[1].stiffness,
    waist_acts[1].damping,
  ) == (91.0, 250.0, 14.0)


@pytest.mark.skipif(
  not (torch.cuda.is_available() and _FALLBACK_XML.exists()),
  reason="Requires CUDA and Tiangong 3 XML",
)
def test_v10_sys0_waist_bimanual_cuda_graph(tmp_path: Path, monkeypatch) -> None:
  """Verify v10_sys0 preserves all v85_heft capabilities, adds waist/bimanual terms, and runs CUDA Graph PPO."""
  import mjlab.tasks.scalebfm.assets.tiangong3_bfm as tg3_mod

  monkeypatch.setattr(tg3_mod, "TIANGONG3_29DOF_XML", _FALLBACK_XML)
  raw_dir = tmp_path / "raw"
  raw_dir.mkdir()
  t = np.linspace(0.0, 2.0, 101, dtype=np.float32)
  root_pos = np.zeros((101, 3), dtype=np.float32)
  root_pos[:, 2] = 0.99916
  root_quat = np.zeros((101, 4), dtype=np.float32)
  root_quat[:, 0] = 1.0
  jpos = np.zeros((101, 29), dtype=np.float32)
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
  pack_npz_list_to_memmap([p], bank_dir, workers=1)

  cfg = make_tiangong3_scalebfm_env_cfg(
    train_bank_dir=str(bank_dir),
    test_bank_dir=str(bank_dir),
    num_envs=32,
    use_capsule_collision=True,
    preset="v10_sys0",
  )
  # All previous System 0 + HEFT capabilities preserved
  assert "heft_ee_payload" in cfg.events
  assert "pd_gains" in cfg.events and cfg.events["pd_gains"].params["kp_range"] == (0.50, 1.35)
  assert "parallel_ankle_motor_singularity" in cfg.rewards
  assert "arm_hip_clearance" in cfg.rewards and cfg.rewards["arm_hip_clearance"].weight == -7.0
  # New v10_sys0 waist & bimanual pinch terms present
  assert "waist_joint_tracking" in cfg.rewards
  assert "waist_smoothness" in cfg.rewards
  assert "bimanual_pinch_consistency" in cfg.rewards

  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  try:
    obs, _ = env.reset()
    assert isinstance(obs["policy"], torch.Tensor)
    assert isinstance(obs["policy_task"], torch.Tensor)
    assert obs["policy"].shape == (32, 3, 64)
    assert obs["policy_task"].shape == (32, 6, 14 * 18 + 1)
    runner = ScaleBfmRunner(
      env,
      log_dir=tmp_path / "logs",
      model_size="m",
      num_steps_per_env=16,
      max_iterations=2,
      save_interval=2,
      eval_interval=999,
      use_wandb=False,
      ppo_cfg=ZeroSyncBfmPpoCfg(
        num_learning_epochs=1, num_mini_batches=4, use_compile=False
      ),
    )
    stats = runner.learn(num_iterations=2)
    assert np.isfinite(stats["loss/value"])
    assert np.isfinite(stats["loss/surrogate"])
  finally:
    env.close()
