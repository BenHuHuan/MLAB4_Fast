#!/usr/bin/env python3
"""Comprehensive GPU 1 Benchmark & Multi-Seed Lossless Parity Suite for ScaleBFM Transformer Fast.

Measures real RTX PRO 6000 Blackwell (or any CUDA GPU) numbers for:
  1. Experiment A: Kernel/Step micro-benchmarks (L1 gather, L3 dedup obs, L4+L6 kernels,
     precision error audit, CUDA sync audit).
  2. Experiment B: End-to-end 7-way ablation FPS benchmark on Tiangong 3 (8,192 envs,
     XXXL-6L 67.37M Transformer + 64 steps/env = 524,288 transitions/iter).
  3. Experiment C: Controlled multi-seed RL convergence parity (N=4 seeds, 25 iters,
     2,048 envs x 32 steps = 1.64M steps/seed, two-sided Welch t-test p > 0.05) across
     Baseline Eager CPU-Memmap FP32 vs Fast L1-L7 (FP32, FP16+GradScaler, BF16).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, cast

from mjlab.utils.cpu_runtime import bootstrap_cpu_env_before_torch

bootstrap_cpu_env_before_torch()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.scalebfm.config.tiangong3_29dof import (  # noqa: E402
  make_tiangong3_scalebfm_env_cfg,
)
from mjlab.tasks.scalebfm.data.memmap_bank import (  # noqa: E402
  GpuMotionBankCache,
  MotionMemmapBank,
)
from mjlab.tasks.scalebfm.mdp.commands import BfmMotionCommand  # noqa: E402
from mjlab.tasks.scalebfm.rl.actor_critic_bfm import (  # noqa: E402
  ActorCriticHumanoidTransformer,
)
from mjlab.tasks.scalebfm.rl.runner import ScaleBfmRunner  # noqa: E402
from mjlab.tasks.scalebfm.rl.triton_rmsnorm import fused_add_rms_norm  # noqa: E402
from mjlab.tasks.scalebfm.rl.triton_tiny_attn import (  # noqa: E402
  _math_attn_bshd,
  tiny_attn_bshd_fused_qk,
)
from mjlab.tasks.scalebfm.rl.zero_sync_bfm_ppo import (  # noqa: E402
  ZeroSyncBfmPPO,
  ZeroSyncBfmPpoCfg,
)
from mjlab.utils.lab_api.math import (  # noqa: E402
  quat_apply,
  quat_conjugate,
  quat_inv,
  quat_mul,
)


def _welch_ttest(a: list[float], b: list[float]) -> tuple[float, float]:
  """Two-sided Welch t-test returning (t_stat, p_value) using scipy if available."""
  try:
    from scipy import stats as sp_stats

    res = cast(Any, sp_stats.ttest_ind(a, b, equal_var=False))
    return float(res.statistic), float(res.pvalue)
  except Exception:
    xa, xb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    va, vb = xa.var(ddof=1), xb.var(ddof=1)
    na, nb = len(xa), len(xb)
    se = math.sqrt(va / na + vb / nb + 1e-30)
    t_stat = float((xa.mean() - xb.mean()) / se)
    p_val = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))
    return t_stat, p_val


def _cuda_time_ms(fn, *, warmup: int = 10, iters: int = 50) -> float:
  for _ in range(warmup):
    fn()
  torch.cuda.synchronize()
  start = torch.cuda.Event(enable_timing=True)
  end = torch.cuda.Event(enable_timing=True)
  start.record()
  for _ in range(iters):
    fn()
  end.record()
  torch.cuda.synchronize()
  return float(start.elapsed_time(end)) / float(iters)


def run_experiment_a(bank_dir: Path) -> dict[str, Any]:
  """Experiment A: Micro-benchmarks (L1, L3, L4, L6, precision error, CUDA sync audit)."""
  print("\n" + "=" * 72)
  print("EXPERIMENT A: Micro-Benchmarks, Precision Error & Sync Audit")
  print("=" * 72)
  dev = torch.device("cuda:0")
  out: dict[str, Any] = {}

  # A1: L1 Motion Gather (8,192 envs x 9 frames on real Tiangong 3 bank)
  bank = MotionMemmapBank(bank_dir)
  gpu_cache = GpuMotionBankCache(bank, dev)
  n_envs = 8192
  gidx_cpu = torch.randint(0, bank.num_frames, (n_envs, 9), dtype=torch.long)
  gidx_gpu = gidx_cpu.to(dev)
  gidx_flat = gidx_gpu.reshape(-1)

  def _cpu_gather():
    bp = bank.gather(bank.body_pos_w, gidx_cpu, dev)
    bq = bank.gather(bank.body_quat_w, gidx_cpu, dev)
    blv = bank.gather(bank.body_lin_vel_w, gidx_cpu[:, :7], dev)
    bav = bank.gather(bank.body_ang_vel_w, gidx_cpu[:, :7], dev)
    return bp, bq, blv, bav

  assert gpu_cache.body_pos_w is not None
  assert gpu_cache.body_quat_w is not None
  assert gpu_cache.body_lin_vel_w is not None
  assert gpu_cache.body_ang_vel_w is not None
  g_bp, g_bq = gpu_cache.body_pos_w, gpu_cache.body_quat_w
  g_blv, g_bav = gpu_cache.body_lin_vel_w, gpu_cache.body_ang_vel_w

  def _gpu_gather():
    bp = torch.index_select(g_bp, 0, gidx_flat).view(n_envs, 9, 14, 3)
    bq = torch.index_select(g_bq, 0, gidx_flat).view(n_envs, 9, 14, 4)
    g7 = gidx_gpu[:, :7].reshape(-1)
    blv = torch.index_select(g_blv, 0, g7).view(n_envs, 7, 14, 3)
    bav = torch.index_select(g_bav, 0, g7).view(n_envs, 7, 14, 3)
    return bp, bq, blv, bav

  ms_cpu_g = _cuda_time_ms(_cpu_gather, warmup=5, iters=30)
  ms_gpu_g = _cuda_time_ms(_gpu_gather, warmup=10, iters=100)
  out["l1_gather"] = {
    "cpu_memmap_ms": round(ms_cpu_g, 4),
    "gpu_cache_ms": round(ms_gpu_g, 4),
    "speedup_x": round(ms_cpu_g / max(ms_gpu_g, 1e-6), 2),
  }
  print(
    f"  [L1 Gather 8192x9] CPU={ms_cpu_g:.3f}ms vs GPU={ms_gpu_g:.4f}ms "
    f"({out['l1_gather']['speedup_x']}x)"
  )

  # A2: L3 Task Obs (8,192 envs legacy 13-frame vs dedup 9-frame analytic)
  cfg_env = make_tiangong3_scalebfm_env_cfg(
    train_bank_dir=str(bank_dir),
    test_bank_dir=str(bank_dir),
    num_envs=n_envs,
    use_capsule_collision=True,
    motion_bank_mode="gpu_cache",
  )
  env = ManagerBasedRlEnv(cfg=cfg_env, device="cuda:0")
  try:
    env.reset()
    cmd: BfmMotionCommand = env.command_manager.get_term("motion")  # type: ignore[assignment]
    a_idx = (0, 1, 2, 3, 4, -1)
    c_idx = (0, 1, 2, 4, 8, 16, 32)

    def _legacy_task_obs():
      cmd._clear_step_caches()
      res = []
      for fidx, with_vel in ((a_idx, False), (c_idx, True)):
        nb, nf = 14, len(fidx)
        bp = cmd.body_pos_w_future_manual(fidx)
        bq = cmd.body_quat_w_future_manual(fidx)
        qi = quat_inv(cmd.robot_anchor_quat_w)[:, None, None, :].expand(-1, nf, nb, -1)
        qf = cmd.robot_anchor_quat_w[:, None, None, :].expand(-1, nf, nb, -1)
        res.append(quat_apply(qi, bp - cmd.robot_anchor_pos_w[:, None, None, :]))
        res.append(quat_apply(qi, bp - cmd.robot_body_pos_w[:, None, :, :]))
        q_rel = quat_mul(qi, bq)
        ref_t = torch.zeros_like(q_rel[..., :3])
        ref_t[..., 0] = 1.0
        ref_n = torch.zeros_like(q_rel[..., :3])
        ref_n[..., 2] = 1.0
        res.append(
          torch.cat([quat_apply(q_rel, ref_t), quat_apply(q_rel, ref_n)], dim=-1)
        )
        rel = quat_mul(
          bq,
          quat_conjugate(cmd.robot_body_quat_w[:, None, :, :].expand(-1, nf, -1, -1)),
        )
        rb = quat_mul(quat_mul(qi, rel), qf)
        res.append(torch.cat([quat_apply(rb, ref_t), quat_apply(rb, ref_n)], dim=-1))
        if with_vel:
          bv = cmd.body_lin_vel_w_future_manual(fidx)
          bav = cmd.body_ang_vel_w_future_manual(fidx)
          res.append(quat_apply(qi, bv - cmd.robot_body_lin_vel_w[:, None, :, :]))
          res.append(quat_apply(qi, bav - cmd.robot_body_ang_vel_w[:, None, :, :]))
      return res

    def _dedup_task_obs():
      cmd._clear_step_caches()
      return (
        cmd.get_dedup_task_obs(a_idx, "target_pos"),
        cmd.get_dedup_task_obs(a_idx, "target_pos_rel"),
        cmd.get_dedup_task_obs(a_idx, "target_rot"),
        cmd.get_dedup_task_obs(a_idx, "target_rot_rel"),
        cmd.get_dedup_task_obs(a_idx, "time_offsets"),
        cmd.get_dedup_task_obs(c_idx, "target_pos"),
        cmd.get_dedup_task_obs(c_idx, "target_pos_rel"),
        cmd.get_dedup_task_obs(c_idx, "target_rot"),
        cmd.get_dedup_task_obs(c_idx, "target_rot_rel"),
        cmd.get_dedup_task_obs(c_idx, "target_vel_rel"),
        cmd.get_dedup_task_obs(c_idx, "target_ang_vel_rel"),
        cmd.get_dedup_task_obs(c_idx, "time_offsets"),
        cmd.get_mode_mapping(),
      )

    ms_leg = _cuda_time_ms(_legacy_task_obs, warmup=5, iters=40)
    ms_ded = _cuda_time_ms(_dedup_task_obs, warmup=5, iters=40)
    out["l3_task_obs"] = {
      "legacy_13frame_ms": round(ms_leg, 4),
      "dedup_9frame_ms": round(ms_ded, 4),
      "speedup_x": round(ms_leg / max(ms_ded, 1e-6), 2),
    }
    print(
      f"  [L3 TaskObs 8192] Legacy={ms_leg:.3f}ms vs Dedup9F={ms_ded:.3f}ms "
      f"({out['l3_task_obs']['speedup_x']}x)"
    )
  finally:
    env.close()
    del env
    gc.collect()
    torch.cuda.empty_cache()

  # A3: L4 TinyAttn v2 & L6 Add+RMSNorm precision accuracy + speed (XXXL-6L dims)
  B, S, H, D = 8192, 6, 12, 64
  torch.manual_seed(0)
  out["l4_tiny_attn_v2"] = {}
  for name, dtype, use_ieee in [
    ("fp32_ieee", torch.float32, True),
    ("fp32_tf32", torch.float32, False),
    ("fp16", torch.float16, False),
    ("bf16", torch.bfloat16, False),
  ]:
    qk = torch.randn(B, S, 2 * H * D, device=dev, dtype=dtype, requires_grad=True)
    v = torch.randn(B, S, H, D, device=dev, dtype=dtype, requires_grad=True)
    g = torch.randn(B, S, H, D, device=dev, dtype=dtype)
    qk32 = qk.detach().float().requires_grad_(True)
    v32 = v.detach().float().requires_grad_(True)
    qr, kr = qk32.chunk(2, dim=-1)
    ref_o = _math_attn_bshd(
      qr.view(B, S, H, D), kr.view(B, S, H, D), v32, mask_last=True
    )
    ref_o.backward(g.float())

    o = tiny_attn_bshd_fused_qk(qk, v, mask_last=True, use_ieee=use_ieee)
    o.backward(g)
    fwd_err = float((o.float() - ref_o).abs().max().item())
    assert qk.grad is not None and qk32.grad is not None
    dqk_err = float((qk.grad.float() - qk32.grad).abs().max().item())

    def _run_triton(_qk=qk, _v=v, _g=g, _ieee=use_ieee):
      _qk.grad = _v.grad = None
      y = tiny_attn_bshd_fused_qk(_qk, _v, mask_last=True, use_ieee=_ieee)
      y.backward(_g)

    def _run_math(_qk=qk, _v=v, _g=g):
      _qk.grad = _v.grad = None
      q_, k_ = _qk.chunk(2, dim=-1)
      y = _math_attn_bshd(q_.view(B, S, H, D), k_.view(B, S, H, D), _v, mask_last=True)
      y.backward(_g)

    ms_tri = _cuda_time_ms(_run_triton, warmup=10, iters=50)
    ms_mth = _cuda_time_ms(_run_math, warmup=10, iters=50)
    out["l4_tiny_attn_v2"][name] = {
      "triton_fwd_bwd_ms": round(ms_tri, 4),
      "math_fwd_bwd_ms": round(ms_mth, 4),
      "speedup_x": round(ms_mth / max(ms_tri, 1e-6), 2),
      "fwd_max_err_vs_fp32": fwd_err,
      "dqk_max_err_vs_fp32": dqk_err,
    }
    print(
      f"  [L4 TinyAttn {name:9s}] Triton={ms_tri:.3f}ms vs Math={ms_mth:.3f}ms "
      f"({ms_mth / ms_tri:.2f}x) | fwd_err={fwd_err:.2e} dqk_err={dqk_err:.2e}"
    )

  # A4: L6 Persistent Zero-Atomic Add+RMSNorm vs PyTorch (B=8192, S=6, D=768)
  out["l6_add_rmsnorm"] = {}
  for name, dtype in [
    ("fp32", torch.float32),
    ("fp16", torch.float16),
    ("bf16", torch.bfloat16),
  ]:
    x = torch.randn(B, S, 768, device=dev, dtype=dtype, requires_grad=True)
    r = torch.randn(B, S, 768, device=dev, dtype=dtype, requires_grad=True)
    w = torch.randn(768, device=dev, dtype=torch.float32, requires_grad=True)
    gy = torch.randn_like(x)
    gnx = torch.randn_like(x)

    def _run_l6(_x=x, _r=r, _w=w, _gy=gy, _gnx=gnx):
      _x.grad = _r.grad = _w.grad = None
      y, nx = fused_add_rms_norm(_x, _r, _w, 1e-8)
      (y * _gy + nx * _gnx).sum().backward()

    def _run_pt(_x=x, _r=r, _w=w, _gy=gy, _gnx=gnx, _dt=dtype):
      _x.grad = _r.grad = _w.grad = None
      nx = _x + _r
      y = F.rms_norm(nx, (768,), _w.to(_dt), 1e-8)
      (y * _gy + nx * _gnx).sum().backward()

    ms_l6 = _cuda_time_ms(_run_l6, warmup=10, iters=50)
    ms_pt = _cuda_time_ms(_run_pt, warmup=10, iters=50)
    out["l6_add_rmsnorm"][name] = {
      "triton_ms": round(ms_l6, 4),
      "pytorch_ms": round(ms_pt, 4),
      "speedup_x": round(ms_pt / max(ms_l6, 1e-6), 2),
    }
    print(
      f"  [L6 Add+RMSNorm {name:4s}] Triton={ms_l6:.3f}ms vs PyTorch={ms_pt:.3f}ms "
      f"({ms_pt / ms_l6:.2f}x)"
    )

  # A5: CUDA Sync Audit during ZeroSyncBfmPPO.update() across fp32, fp16 (GradScaler), bf16
  out["sync_audit"] = {}
  obs_dummy = {
    "policy": torch.randn(1024, 3, 64, device=dev),
    "policy_task": torch.randn(1024, 6, 253, device=dev),
    "critic": torch.randn(1024, 3, 257, device=dev),
    "critic_task": torch.randn(1024, 7, 337, device=dev),
    "action": torch.randn(1024, 3, 29, device=dev),
    "mode": torch.ones(1024, 14, device=dev),
    "mode_mapping": torch.ones(1024, 253, device=dev),
  }
  for prec in ("fp32", "fp16", "bf16"):
    pol = ActorCriticHumanoidTransformer(
      obs_dummy, 29, embedding_dim=256, num_heads=4, ff_dim=256, num_layers=4
    )
    ppo = ZeroSyncBfmPPO(
      pol,
      ZeroSyncBfmPpoCfg(
        precision=cast(Any, prec),
        use_compile=False,
        use_dual_stream=True,
        num_learning_epochs=2,
        num_mini_batches=8,
      ),
      dev,
    )
    ppo.init_storage(1024, 4, obs_dummy, 29)
    for _ in range(4):
      act, val, lp, mu, sig = ppo.act(obs_dummy)
      ppo.storage.add_transitions(  # type: ignore[union-attr]
        obs_dummy,
        act,
        torch.randn(1024, device=dev),
        torch.zeros(1024, dtype=torch.uint8, device=dev),
        val,
        lp,
        mu,
        sig,
      )
    ppo.storage.compute_returns(ppo.evaluate(obs_dummy), 0.99, 0.95)  # type: ignore[union-attr]
    _ = ppo.update()
    for _ in range(4):
      act, val, lp, mu, sig = ppo.act(obs_dummy)
      ppo.storage.add_transitions(  # type: ignore[union-attr]
        obs_dummy,
        act,
        torch.randn(1024, device=dev),
        torch.zeros(1024, dtype=torch.uint8, device=dev),
        val,
        lp,
        mu,
        sig,
      )
    ppo.storage.compute_returns(ppo.evaluate(obs_dummy), 0.99, 0.95)  # type: ignore[union-attr]
    with torch.profiler.profile(
      activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
      ]
    ) as prof:
      _ = ppo.update()
    sync_calls = 0
    for ev in prof.key_averages():
      if ev.key in ("cudaStreamSynchronize", "cudaDeviceSynchronize"):
        sync_calls += int(ev.count)
    out["sync_audit"][prec] = {"cuda_sync_calls_per_16mb_update": sync_calls}
    print(
      f"  [Sync Audit {prec:4s} 16 mini-batches] cudaStreamSynchronize calls = {sync_calls}"
    )

  return out


def run_experiment_b(
  train_bank: Path,
  test_bank: Path,
  *,
  model_size: str = "xxxl_6l",
  num_envs: int = 8192,
  num_steps: int = 64,
  num_minibatches: int = 64,
  timed_iters: int = 2,
  work_dir: Path,
) -> dict[str, Any]:
  """Experiment B: 7-way end-to-end ablation FPS benchmark on real Tiangong 3 bank."""
  print("\n" + "=" * 72)
  print(
    f"EXPERIMENT B: End-to-End 7-Way Ablation ({model_size}, {num_envs} envs x {num_steps} steps)"
  )
  print("=" * 72)
  configs: list[tuple[str, dict[str, Any]]] = [
    (
      "A0_baseline_cpu_fp32_eager",
      dict(
        bank="cpu_memmap",
        env_graph=False,
        prec="fp32",
        compile=False,
        dual=False,
        rms=False,
      ),
    ),
    (
      "A1_l1_gpucache_l3_dedup_fp32",
      dict(
        bank="gpu_cache",
        env_graph=False,
        prec="fp32",
        compile=False,
        dual=False,
        rms=False,
      ),
    ),
    (
      "A2_plus_l2_envgraph_fp32",
      dict(
        bank="gpu_cache",
        env_graph=True,
        prec="fp32",
        compile=False,
        dual=False,
        rms=False,
      ),
    ),
    (
      "A3_full_l1_l7_fp32_ieee",
      dict(
        bank="gpu_cache",
        env_graph=True,
        prec="fp32",
        compile=True,
        dual=True,
        rms=True,
      ),
    ),
    (
      "A4_full_l1_l7_tf32",
      dict(
        bank="gpu_cache",
        env_graph=True,
        prec="tf32",
        compile=True,
        dual=True,
        rms=True,
      ),
    ),
    (
      "A5_full_l1_l7_fp16_scaler",
      dict(
        bank="gpu_cache",
        env_graph=True,
        prec="fp16",
        compile=True,
        dual=True,
        rms=True,
      ),
    ),
    (
      "A6_full_l1_l7_bf16",
      dict(
        bank="gpu_cache",
        env_graph=True,
        prec="bf16",
        compile=True,
        dual=True,
        rms=True,
      ),
    ),
  ]

  results: dict[str, Any] = {}
  for name, c in configs:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = make_tiangong3_scalebfm_env_cfg(
      train_bank_dir=str(train_bank),
      test_bank_dir=str(test_bank),
      num_envs=num_envs,
      use_capsule_collision=True,
      motion_bank_mode=c["bank"],
      gpu_cache_max_bytes=8 * 1024**3 if c["bank"] == "gpu_cache" else None,
    )
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
      runner = ScaleBfmRunner(
        env,
        log_dir=work_dir / f"ablation_{name}",
        model_size=model_size,
        num_steps_per_env=num_steps,
        max_iterations=1 + timed_iters,
        save_interval=0,
        eval_interval=0,
        use_wandb=False,
        enable_cpu_optimizations=True,
        enable_env_graph=c["env_graph"],
        use_fused_add_rmsnorm=c["rms"],
        ppo_cfg=ZeroSyncBfmPpoCfg(
          precision=c["prec"],
          num_learning_epochs=2,
          num_mini_batches=num_minibatches,
          use_compile=c["compile"],
          use_dual_stream=c["dual"],
        ),
      )
      fps_list, col_list, upd_list = [], [], []
      cmd: BfmMotionCommand = env.command_manager.get_term("motion")  # type: ignore[assignment]
      try:
        for it in range(1 + timed_iters):
          t0 = time.perf_counter()
          mg = getattr(env, "_mega_step_graph", None)
          if mg is not None:
            mg.begin_iteration(num_steps)
          with torch.inference_mode():
            for _ in range(num_steps):
              act, val, lp, mu, sig = runner.alg.act(runner._obs)
              runner.alg.storage.stage_obs(runner._obs)  # type: ignore[union-attr]
              nxt, rew, term, trunc, _ = env.step(act)
              dones = (term | trunc).to(torch.uint8)
              brew = rew + runner.alg.cfg.gamma * val.squeeze(-1) * trunc.float()
              runner.alg.storage.commit_transition(  # type: ignore[union-attr]
                act, brew, dones, val, lp, mu, sig
              )
              runner._obs = cast(dict[str, torch.Tensor], nxt)
            last_v = runner.alg.evaluate(runner._obs)
            runner.alg.storage.compute_returns(last_v, 0.99, 0.95)  # type: ignore[union-attr]
          torch.cuda.synchronize()
          t_col = time.perf_counter() - t0
          t1 = time.perf_counter()
          cmd.maybe_prefetch_gpu_cache()
          _ = runner.alg.update()
          cmd.maybe_swap_gpu_cache()
          torch.cuda.synchronize()
          t_upd = time.perf_counter() - t1
          fps_now = (num_envs * num_steps) / (t_col + t_upd)
          print(
            f"    iter {it}: FPS={fps_now:9.1f} (col={t_col:.2f}s upd={t_upd:.2f}s)",
            flush=True,
          )
          if it >= 1:
            fps_list.append(fps_now)
            col_list.append(t_col)
            upd_list.append(t_upd)
      finally:
        runner.close()
      peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
      results[name] = {
        "fps_mean": round(float(np.mean(fps_list)), 1),
        "collect_s": round(float(np.mean(col_list)), 3),
        "update_s": round(float(np.mean(upd_list)), 3),
        "iter_s": round(float(np.mean(col_list) + np.mean(upd_list)), 3),
        "peak_vram_gb": round(peak_gb, 2),
        "mega_graph": bool(runner.step_opt_report.get("mega_step_graph", False)),
      }
      print(
        f"  [{name:30s}] FPS={results[name]['fps_mean']:9.1f} "
        f"(col={results[name]['collect_s']:.3f}s, upd={results[name]['update_s']:.3f}s) "
        f"VRAM={peak_gb:.2f}GB graph={results[name]['mega_graph']}"
      )
    finally:
      env.close()
      del env
      gc.collect()
      torch.cuda.empty_cache()

  base_fps = results["A0_baseline_cpu_fp32_eager"]["fps_mean"]
  for v in results.values():
    v["speedup_vs_a0"] = round(v["fps_mean"] / max(base_fps, 1e-6), 2)
  return results


def run_experiment_c(
  bank_dir: Path,
  *,
  seeds: list[int],
  num_envs: int = 2048,
  num_steps: int = 32,
  num_iters: int = 25,
  model_size: str = "m",
  work_dir: Path,
) -> dict[str, Any]:
  """Experiment C: Multi-seed RL convergence parity with Welch t-test (p > 0.05)."""
  print("\n" + "=" * 72)
  print(
    f"EXPERIMENT C: Multi-Seed Lossless RL Parity ({len(seeds)} seeds x {num_iters} iters, "
    f"{num_envs} envs x {num_steps} steps = {num_envs * num_steps * num_iters / 1e6:.2f}M steps/seed)"
  )
  print("=" * 72)

  modes: list[tuple[str, dict[str, Any]]] = [
    (
      "baseline_cpu_fp32",
      dict(
        bank="cpu_memmap",
        env_graph=False,
        prec="fp32",
        compile=False,
        dual=False,
        rms=False,
      ),
    ),
    (
      "fast_l1_l7_fp32_ieee",
      dict(
        bank="gpu_cache",
        env_graph=True,
        prec="fp32",
        compile=True,
        dual=True,
        rms=True,
      ),
    ),
    (
      "fast_l1_l7_fp16_scaler",
      dict(
        bank="gpu_cache",
        env_graph=True,
        prec="fp16",
        compile=True,
        dual=True,
        rms=True,
      ),
    ),
    (
      "fast_l1_l7_bf16",
      dict(
        bank="gpu_cache",
        env_graph=True,
        prec="bf16",
        compile=True,
        dual=True,
        rms=True,
      ),
    ),
  ]

  per_mode: dict[str, list[dict[str, float]]] = {m[0]: [] for m in modes}
  for mode_name, c in modes:
    for seed in seeds:
      torch.manual_seed(seed)
      np.random.seed(seed)
      torch.cuda.manual_seed_all(seed)
      cfg = make_tiangong3_scalebfm_env_cfg(
        train_bank_dir=str(bank_dir),
        test_bank_dir=str(bank_dir),
        num_envs=num_envs,
        use_capsule_collision=True,
        motion_bank_mode=c["bank"],
      )
      cfg.seed = seed
      env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
      try:
        runner = ScaleBfmRunner(
          env,
          log_dir=work_dir / f"parity_{mode_name}_s{seed}",
          model_size=model_size,
          num_steps_per_env=num_steps,
          max_iterations=num_iters,
          save_interval=0,
          eval_interval=num_iters,
          use_wandb=False,
          enable_cpu_optimizations=False,
          enable_env_graph=c["env_graph"],
          use_fused_add_rmsnorm=c["rms"],
          ppo_cfg=ZeroSyncBfmPpoCfg(
            precision=c["prec"],
            actor_learning_rate=3e-4,
            critic_learning_rate=1e-3,
            num_learning_epochs=2,
            num_mini_batches=16,
            use_compile=c["compile"],
            use_dual_stream=c["dual"],
          ),
        )
        stats = runner.learn(num_iterations=num_iters)
        rec = {
          "seed": float(seed),
          "mean_step_reward": float(stats["train/mean_step_reward"]),
          "error_body_pos_g": float(stats["train/error_body_pos_g"]),
          "error_anchor_pos": float(stats["train/error_anchor_pos"]),
          "eval_wb14_err_g": float(
            stats.get("eval/WholeBody-14_error_body_pos_g", float("nan"))
          ),
          "fps": float(stats["perf/fps"]),
        }
        per_mode[mode_name].append(rec)
        print(
          f"  [{mode_name:23s} seed={seed}] rew={rec['mean_step_reward']:.3f} "
          f"err_g={rec['error_body_pos_g']:.4f}m eval_wb14={rec['eval_wb14_err_g']:.4f}m "
          f"FPS={rec['fps']:8.0f}"
        )
      finally:
        env.close()
        del env
        gc.collect()
        torch.cuda.empty_cache()

  summary: dict[str, Any] = {"per_seed": per_mode, "welch_vs_baseline": {}}
  base_recs = per_mode["baseline_cpu_fp32"]
  for mode_name, recs in per_mode.items():
    entry: dict[str, Any] = {}
    for metric in (
      "mean_step_reward",
      "error_body_pos_g",
      "error_anchor_pos",
      "eval_wb14_err_g",
      "fps",
    ):
      vals = [r[metric] for r in recs]
      entry[f"{metric}_mean"] = round(float(np.mean(vals)), 5)
      entry[f"{metric}_std"] = round(float(np.std(vals, ddof=1)), 5)
      if mode_name != "baseline_cpu_fp32" and metric != "fps":
        bvals = [r[metric] for r in base_recs]
        t_stat, p_val = _welch_ttest(vals, bvals)
        entry[f"{metric}_welch_t"] = round(t_stat, 4)
        entry[f"{metric}_welch_p"] = round(p_val, 4)
    summary["welch_vs_baseline"][mode_name] = entry
    print(f"  SUMMARY [{mode_name}]: {json.dumps(entry)}")
  return summary


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument(
    "--train-bank",
    type=Path,
    default=Path("/data/HUAN/scalebfm_tiangong3/data/memmap_bank/train"),
  )
  ap.add_argument(
    "--test-bank",
    type=Path,
    default=Path("/data/HUAN/scalebfm_tiangong3/data/memmap_bank/test"),
  )
  ap.add_argument(
    "--work-dir",
    type=Path,
    default=Path("/data/HUAN/scalebfm_tiangong3/logs/bench_transformer_fast"),
  )
  ap.add_argument(
    "--json-out",
    type=Path,
    default=Path(
      "/data/HUAN/scalebfm_tiangong3/logs/bench_transformer_fast/results.json"
    ),
  )
  ap.add_argument("--skip-a", action="store_true")
  ap.add_argument("--skip-b", action="store_true")
  ap.add_argument("--skip-c", action="store_true")
  args = ap.parse_args()

  args.work_dir.mkdir(parents=True, exist_ok=True)
  props = torch.cuda.get_device_properties(0)
  report: dict[str, Any] = {
    "gpu_name": props.name,
    "compute_capability": f"sm_{props.major}{props.minor}",
    "sm_count": props.multi_processor_count,
    "torch_version": torch.__version__,
  }
  if not args.skip_a:
    report["experiment_a"] = run_experiment_a(args.test_bank)
  if not args.skip_b:
    report["experiment_b_xxxl6l_8192"] = run_experiment_b(
      args.train_bank,
      args.test_bank,
      model_size="xxxl_6l",
      num_envs=8192,
      num_steps=64,
      num_minibatches=64,
      timed_iters=2,
      work_dir=args.work_dir,
    )
    report["experiment_b_m_8192"] = run_experiment_b(
      args.test_bank,
      args.test_bank,
      model_size="m",
      num_envs=8192,
      num_steps=64,
      num_minibatches=64,
      timed_iters=2,
      work_dir=args.work_dir,
    )
  if not args.skip_c:
    report["experiment_c_parity"] = run_experiment_c(
      args.test_bank,
      seeds=[101, 202, 303, 404],
      num_envs=2048,
      num_steps=32,
      num_iters=25,
      model_size="m",
      work_dir=args.work_dir,
    )
  args.json_out.parent.mkdir(parents=True, exist_ok=True)
  args.json_out.write_text(json.dumps(report, indent=2))
  print(f"\nSaved full benchmark & parity JSON -> {args.json_out}")


if __name__ == "__main__":
  main()
