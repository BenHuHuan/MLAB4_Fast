"""End-to-end GPU tests for ScaleBFM ported to MLAB4_Fast (MuJoCo 4.0) on Tiangong 3 (29-DOF)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.scalebfm.assets.tiangong3_bfm import (
  TIANGONG3_29DOF_JOINT_NAMES,
  TIANGONG3_29DOF_XML,
)
from mjlab.tasks.scalebfm.config.tiangong3_29dof import make_tiangong3_scalebfm_env_cfg
from mjlab.tasks.scalebfm.data.memmap_bank import MotionMemmapBank
from mjlab.tasks.scalebfm.data.pack_memmap import pack_npz_list_to_memmap
from mjlab.tasks.scalebfm.mdp.commands import BfmMotionCommand
from mjlab.tasks.scalebfm.mdp.math_utils import quat_to_tan_norm
from mjlab.tasks.scalebfm.rl.runner import ScaleBfmRunner
from mjlab.tasks.scalebfm.rl.zero_sync_bfm_ppo import ZeroSyncBfmPpoCfg
from mjlab.utils.lab_api.math import quat_apply, quat_conjugate, quat_inv, quat_mul

_LIVE_MODEL_500 = Path(
  "/data/HUAN/scalebfm_tiangong3/logs/tiangong3_bfm_xxxl6l_v1/model_500.pt"
)

_SKIP_NO_TIANGONG = pytest.mark.skipif(
  not (torch.cuda.is_available() and TIANGONG3_29DOF_XML.exists()),
  reason="Requires CUDA and private Tiangong 3 XML asset",
)


def _build_synthetic_tiangong_bank(tmp_path: Path, num_clips: int = 3) -> Path:
  raw_dir = tmp_path / "raw_npz"
  raw_dir.mkdir(exist_ok=True)
  npz_paths = []
  for k in range(num_clips):
    t = np.linspace(0.0, 2.0, 101, dtype=np.float32)
    root_pos = np.zeros((101, 3), dtype=np.float32)
    root_pos[:, 0] = 0.05 * k * t
    root_pos[:, 2] = 0.99916
    root_quat = np.zeros((101, 4), dtype=np.float32)
    root_quat[:, 0] = 1.0
    jpos = np.zeros((101, 29), dtype=np.float32)
    jpos[:, 15] = 0.2 * np.sin(2.0 * np.pi * t)
    p = raw_dir / f"clip_{k}.npz"
    np.savez(
      p,
      fps=np.array(50.0),
      joint_names=np.array(TIANGONG3_29DOF_JOINT_NAMES),
      root_pos_w=root_pos,
      root_quat_w=root_quat,
      joint_pos=jpos,
    )
    npz_paths.append(p)
  bank_dir = tmp_path / "bank"
  pack_npz_list_to_memmap(npz_paths, bank_dir, workers=2)
  return bank_dir


@_SKIP_NO_TIANGONG
def test_scalebfm_tiangong3_end_to_end_fk_obs_modes_and_ppo(tmp_path: Path) -> None:
  bank_dir = _build_synthetic_tiangong_bank(tmp_path)
  bank = MotionMemmapBank(bank_dir)
  assert bank.num_motions == 3
  assert bank.num_frames == 303
  assert bank.body_pos_w.shape == (303, 14, 3)

  cfg = make_tiangong3_scalebfm_env_cfg(
    train_bank_dir=str(bank_dir),
    test_bank_dir=str(bank_dir),
    num_envs=32,
    use_capsule_collision=True,
  )
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  try:
    obs, _ = env.reset()
    assert env.scene["robot"].num_joints == 29
    assert set(env.scene["robot"].joint_names) == set(TIANGONG3_29DOF_JOINT_NAMES)
    obs_t: dict[str, torch.Tensor] = {}
    for k, v in obs.items():
      assert isinstance(v, torch.Tensor)
      obs_t[k] = v
    assert obs_t["policy"].shape == (32, 3, 3 + 3 + 29 + 29)
    assert obs_t["policy_task"].shape == (32, 6, 14 * (3 + 3 + 6 + 6) + 1)
    assert obs_t["critic_task"].shape == (32, 7, 14 * (3 + 3 + 6 + 6 + 3 + 3) + 1)
    assert obs_t["action"].shape == (32, 3, 29)
    assert obs_t["mode"].shape == (32, 14)
    assert obs_t["mode_mapping"].shape == (32, 14 * (3 + 3 + 6 + 6) + 1)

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
    assert runner.step_opt_report.get("mega_step_graph") is True
    stats = runner.learn(num_iterations=2)
    assert np.isfinite(stats["loss/value"])
    assert np.isfinite(stats["loss/surrogate"])
    assert "eval/WholeBody-14_error_body_pos_g" in stats
    assert (tmp_path / "logs" / "model_2.pt").exists()
  finally:
    env.close()


@_SKIP_NO_TIANGONG
def test_scalebfm_dt0_reset_wraparound_and_dedup_obs_exact_parity(
  tmp_path: Path,
) -> None:
  """Verify Bug 3a (dt==0 does not skip frame 0), Bug 3b (wraparound sim.forward), and L3 dedup exactness."""
  bank_dir = _build_synthetic_tiangong_bank(tmp_path)
  cfg = make_tiangong3_scalebfm_env_cfg(
    train_bank_dir=str(bank_dir),
    test_bank_dir=str(bank_dir),
    num_envs=16,
    use_capsule_collision=True,
    motion_bank_mode="cpu_memmap",
  )
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  try:
    env.reset()
    cmd: BfmMotionCommand = env.command_manager.get_term("motion")  # type: ignore[assignment]
    assert cmd.using_gpu_cache is False

    # Bug 3a: compute with dt=0 on freshly reset envs must NOT advance time_steps!
    cmd.time_steps.zero_()
    dt_vec = torch.zeros(16, device=env.device)
    dt_vec[8:] = env.step_dt
    cmd.compute(dt=dt_vec, env_ids=None)
    assert (cmd.time_steps[:8] == 0).all()
    assert (cmd.time_steps[8:] == 1).all()

    # Bug 3b: forcing wraparound on env 0 must resample AND refresh robot body kinematics via sim.forward()!
    cmd.set_eval_mode(True, use_test_set=True)
    cmd.time_steps.zero_()
    cmd.time_steps[0] = cmd.time_totals_active[cmd.motion_ids[0]] - 1
    cmd.compute(dt=env.step_dt, env_ids=None)
    assert int(cmd.time_steps[0].item()) == 0
    # After sim.forward(), robot anchor pos matches newly wrapped reference anchor pos (eval mode = 0 noise).
    pos_err = (cmd.robot_anchor_pos_w[0] - cmd.anchor_pos_w[0]).abs().max().item()
    assert pos_err < 1e-4

    # L3 dedup 9-frame cache exactness vs direct per-frame computation
    for fidx in ((0, 1, 2, 3, 4, -1), (0, 1, 2, 4, 8, 16, 32)):
      nb, nf = len(cmd.cfg.body_names), len(fidx)
      q_inv = quat_inv(cmd.robot_anchor_quat_w)[:, None, None, :].expand(-1, nf, nb, -1)
      q_fwd = cmd.robot_anchor_quat_w[:, None, None, :].expand(-1, nf, nb, -1)
      bp = cmd.body_pos_w_future_manual(fidx)
      bq = cmd.body_quat_w_future_manual(fidx)

      ref_pos = quat_apply(
        q_inv, bp - cmd.robot_anchor_pos_w[:, None, None, :]
      ).reshape(16, nf, -1)
      ref_pos_rel = quat_apply(q_inv, bp - cmd.robot_body_pos_w[:, None, :, :]).reshape(
        16, nf, -1
      )
      ref_rot = quat_to_tan_norm(quat_mul(q_inv, bq)).reshape(16, nf, -1)
      rel_q = quat_mul(
        bq, quat_conjugate(cmd.robot_body_quat_w)[:, None, :, :].expand(-1, nf, -1, -1)
      )
      ref_rot_rel = quat_to_tan_norm(quat_mul(quat_mul(q_inv, rel_q), q_fwd)).reshape(
        16, nf, -1
      )

      d_pos = cmd.get_dedup_task_obs(fidx, "target_pos")
      d_pos_rel = cmd.get_dedup_task_obs(fidx, "target_pos_rel")
      d_rot = cmd.get_dedup_task_obs(fidx, "target_rot")
      d_rot_rel = cmd.get_dedup_task_obs(fidx, "target_rot_rel")
      assert (
        d_pos is not None
        and d_pos_rel is not None
        and d_rot is not None
        and d_rot_rel is not None
      )
      assert (d_pos - ref_pos).abs().max().item() < 1e-6
      assert (d_pos_rel - ref_pos_rel).abs().max().item() < 1e-6
      assert (d_rot - ref_rot).abs().max().item() < 2.5e-6
      assert (d_rot_rel - ref_rot_rel).abs().max().item() < 2.5e-6
  finally:
    env.close()


@_SKIP_NO_TIANGONG
def test_scalebfm_env_graph_storage_stages_pre_step_obs(tmp_path: Path) -> None:
  """Verify ScaleBfmRunner stages pre-step obs BEFORE EnvFullStepGraph mutates obs in-place."""
  bank_dir = _build_synthetic_tiangong_bank(tmp_path)
  cfg = make_tiangong3_scalebfm_env_cfg(
    train_bank_dir=str(bank_dir),
    test_bank_dir=str(bank_dir),
    num_envs=16,
    use_capsule_collision=True,
    motion_bank_mode="gpu_cache",
  )
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  try:
    runner = ScaleBfmRunner(
      env,
      log_dir=tmp_path / "logs",
      model_size="s",
      num_steps_per_env=4,
      max_iterations=1,
      save_interval=0,
      eval_interval=0,
      use_wandb=False,
      enable_cpu_optimizations=False,
      enable_env_graph=True,
      ppo_cfg=ZeroSyncBfmPpoCfg(
        num_learning_epochs=1, num_mini_batches=2, use_compile=False
      ),
    )
    assert runner.step_opt_report.get("mega_step_graph") is True
    # Capture initial obs snapshot BEFORE step 0, run 1 step manually matching runner loop!
    assert runner.alg.storage is not None
    runner_obs: dict[str, torch.Tensor] = {}
    for k, v in runner._obs.items():
      assert isinstance(v, torch.Tensor)
      runner_obs[k] = v
    obs0_snapshot = {k: v.detach().clone() for k, v in runner_obs.items()}
    runner.alg.storage.stage_obs(runner_obs)
    next_obs, _, _, _, _ = env.step(torch.zeros((16, 29), device=env.device))
    next_policy = next_obs["policy"]
    assert isinstance(next_policy, torch.Tensor)
    # Storage slot 0 MUST equal pre-step obs0 (in storage dtype), NOT mutated next_obs!
    staged0 = runner.alg.storage.obs["policy"][0]
    assert torch.equal(staged0, obs0_snapshot["policy"].to(staged0.dtype))
    assert not torch.equal(staged0, next_policy.to(staged0.dtype))
    runner.close()
  finally:
    env.close()


@pytest.mark.skipif(
  not (
    torch.cuda.is_available()
    and TIANGONG3_29DOF_XML.exists()
    and _LIVE_MODEL_500.exists()
  ),
  reason="Requires CUDA, Tiangong 3 XML, and live model_500.pt checkpoint",
)
def test_model_500_hot_reload_strict_compatibility(tmp_path: Path) -> None:
  """Verify 100% strict hot-reload of live GPU0 XXXL-6L model_500.pt (237 keys, _orig_mod., fused Adam)."""
  bank_dir = _build_synthetic_tiangong_bank(tmp_path)
  cfg = make_tiangong3_scalebfm_env_cfg(
    train_bank_dir=str(bank_dir),
    test_bank_dir=str(bank_dir),
    num_envs=16,
    use_capsule_collision=True,
  )
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  try:
    runner = ScaleBfmRunner(
      env,
      log_dir=tmp_path / "logs",
      model_size="xxxl_6l",
      num_steps_per_env=4,
      max_iterations=1,
      save_interval=0,
      eval_interval=0,
      use_wandb=False,
      enable_cpu_optimizations=False,
      ppo_cfg=ZeroSyncBfmPpoCfg(
        precision="fp32",
        num_learning_epochs=1,
        num_mini_batches=2,
        use_compile=False,
      ),
    )
    assert len(runner.policy.state_dict()) == 237
    runner.load(_LIVE_MODEL_500)
    assert runner.current_iter == 500
    stats = runner.learn(num_iterations=1)
    assert np.isfinite(stats["loss/value"])
    assert np.isfinite(stats["loss/surrogate"])
    assert (tmp_path / "logs" / "model_501.pt").exists()
  finally:
    env.close()
