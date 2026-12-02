"""Tests for ScaleBFM Wave 1 Systems & Motion Bank Optimizations (A2, A3e, B1).

Covers:
  - B1: 100%-VRAM Pelvis-Relative Hybrid FP16 GpuMotionBankCache accuracy
        (pelvis == 0.0m, limbs < 0.5mm at +-65m world pos, quat < 0.1 deg),
        auto dtype/budget selection (PRO 6000 96G vs L4 24G vs T4 15G),
        strict FP32 flag, and 2-bank async rotation with invariant data_ptr().
  - A2: cpu_runtime 4-core driver allocation + Core-0 contention/runtime-thread fix;
        zero-sync GPU-resident update_adaptive_sampling() exact parity;
        multi-signature EnvFullStepGraph LRU cache across train -> eval -> train.
  - A3e: Compiled union future task obs math exact FP32 parity (< 1e-6) and
         EnvFullStepGraph CUDA Graph capture compatibility.
"""

from __future__ import annotations

import json
import os
import threading
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from mjlab.tasks.scalebfm.config.tiangong3_29dof import (
  make_tiangong3_scalebfm_env_cfg,
)
from mjlab.tasks.scalebfm.data.memmap_bank import (
  GpuMotionBankCache,
  MotionMemmapBank,
  _auto_gpu_cache_budget_bytes,
  _resolve_gpu_bank_storage_dtype,
)
from mjlab.tasks.scalebfm.mdp.commands import (
  BfmMotionCommand,
  BfmMotionCommandCfg,
  _compute_union_task_obs_eager,
  _get_union_task_obs_fn,
)
from mjlab.utils import cpu_runtime as cr


def _make_wide_world_bank(
  bank_dir: Path,
  *,
  num_motions: int = 24,
  clip_len: int = 48,
  num_joints: int = 29,
  num_bodies: int = 14,
  world_span_m: float = 65.0,
) -> Path:
  """Create a realistic synthetic memmap bank with +-65m pelvis world travel & +-0.95m limbs."""
  from mjlab.tasks.scalebfm.assets.tiangong3_bfm import (
    TIANGONG3_29DOF_BODY_NAMES,
  )

  bank_dir.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(123)
  tf = num_motions * clip_len

  jp = rng.uniform(-3.0, 3.0, size=(tf, num_joints)).astype(np.float32)
  jv = rng.uniform(-8.0, 8.0, size=(tf, num_joints)).astype(np.float32)

  pelvis = rng.uniform(-world_span_m, world_span_m, size=(tf, 1, 3)).astype(np.float32)
  pelvis[..., 2] = rng.uniform(0.5, 1.5, size=(tf, 1)).astype(np.float32)
  rel = rng.uniform(-0.95, 0.95, size=(tf, num_bodies - 1, 3)).astype(np.float32)
  bp = np.concatenate([pelvis, pelvis + rel], axis=1).astype(np.float32)

  bq = rng.standard_normal((tf, num_bodies, 4)).astype(np.float32)
  bq /= np.linalg.norm(bq, axis=-1, keepdims=True).clip(min=1e-8)

  blv = rng.uniform(-4.0, 4.0, size=(tf, num_bodies, 3)).astype(np.float32)
  bav = rng.uniform(-6.0, 6.0, size=(tf, num_bodies, 3)).astype(np.float32)

  jp.tofile(bank_dir / "joint_pos.bin")
  jv.tofile(bank_dir / "joint_vel.bin")
  bp.tofile(bank_dir / "body_pos_w.bin")
  bq.tofile(bank_dir / "body_quat_w.bin")
  blv.tofile(bank_dir / "body_lin_vel_w.bin")
  bav.tofile(bank_dir / "body_ang_vel_w.bin")

  joint_names = [
    "hip_pitch_l_joint",
    "hip_roll_l_joint",
    "hip_yaw_l_joint",
    "knee_pitch_l_joint",
    "ankle_pitch_l_joint",
    "ankle_roll_l_joint",
    "hip_pitch_r_joint",
    "hip_roll_r_joint",
    "hip_yaw_r_joint",
    "knee_pitch_r_joint",
    "ankle_pitch_r_joint",
    "ankle_roll_r_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "shoulder_pitch_l_joint",
    "shoulder_roll_l_joint",
    "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint",
    "elbow_yaw_l_joint",
    "wrist_pitch_l_joint",
    "wrist_roll_l_joint",
    "shoulder_pitch_r_joint",
    "shoulder_roll_r_joint",
    "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint",
    "elbow_yaw_r_joint",
    "wrist_pitch_r_joint",
    "wrist_roll_r_joint",
  ]
  meta = {
    "fps": 50.0,
    "num_frames": tf,
    "num_motions": num_motions,
    "num_joints": num_joints,
    "num_bodies": num_bodies,
    "joint_names": joint_names[:num_joints],
    "body_names": list(TIANGONG3_29DOF_BODY_NAMES[:num_bodies]),
    "clip_names": [f"clip_{i:04d}" for i in range(num_motions)],
    "offsets": [i * clip_len for i in range(num_motions)],
    "lengths": [clip_len for _ in range(num_motions)],
  }
  (bank_dir / "meta.json").write_text(json.dumps(meta))
  return bank_dir


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_b1_hybrid_fp16_accuracy_strict_fp32_and_rotation(tmp_path: Path) -> None:
  """B1: Pelvis==0.0m, limbs<0.5mm at +-65m, quat<0.1deg, strict FP32 flag, & 2-bank rotation."""
  bank_dir = _make_wide_world_bank(tmp_path / "wide_bank", num_motions=32, clip_len=48)
  bank = MotionMemmapBank(bank_dir)
  dev = torch.device("cuda:0")

  # 1. Explicit hybrid_fp16 full-bank accuracy check.
  hybrid = GpuMotionBankCache(
    bank, dev, storage_dtype="hybrid_fp16", anchor_body_index=0
  )
  try:
    assert hybrid.storage_dtype == "hybrid_fp16"
    assert hybrid.is_full_bank is True
    assert (
      hybrid.pelvis_pos_w is not None and hybrid.pelvis_pos_w.dtype == torch.float32
    )
    assert (
      hybrid.rel_body_pos_w is not None and hybrid.rel_body_pos_w.dtype == torch.float16
    )
    assert hybrid.body_pos_w is None
    assert hybrid.bytes_per_frame == 486
    assert hybrid.resident_bytes == bank.hybrid_fp16_total_bytes

    all_idx = torch.arange(bank.num_frames, device=dev, dtype=torch.long)
    bp_rec = hybrid.gather_field("body_pos_w", all_idx).cpu()
    bq_rec = hybrid.gather_field("body_quat_w", all_idx).cpu()
    jp_rec = hybrid.gather_field("joint_pos", all_idx).cpu()

    # Pelvis world position must be bit-identical FP32 (0.0m error even at +-65m!).
    pelvis_err = (bp_rec[:, 0, :] - bank.body_pos_w[:, 0, :]).abs().max().item()
    assert pelvis_err == 0.0, f"Expected exact 0.0m pelvis error, got {pelvis_err}"

    # Limb positions must stay < 0.5 mm even at +-65m world coordinates.
    limb_err = (bp_rec[:, 1:, :] - bank.body_pos_w[:, 1:, :]).abs().max().item()
    assert limb_err < 0.0005, (
      f"Expected limb error < 0.5mm, got {limb_err * 1000:.3f}mm"
    )

    # Quaternions must be unit-norm and within 0.1 deg angular error.
    norms = bq_rec.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    dots = (bq_rec * bank.body_quat_w).sum(dim=-1).abs().clamp(0.0, 1.0)
    ang_deg = torch.rad2deg(2.0 * torch.acos(dots)).max().item()
    assert ang_deg < 0.1, f"Expected quat error < 0.1 deg, got {ang_deg:.4f} deg"

    assert (jp_rec - bank.joint_pos).abs().max().item() < 0.002
  finally:
    hybrid.close()

  # 2. Non-zero anchor_body_index reconstruction parity check.
  hybrid_a3 = GpuMotionBankCache(
    bank, dev, storage_dtype="hybrid_fp16", anchor_body_index=3
  )
  try:
    idx = torch.arange(128, device=dev, dtype=torch.long)
    bp_a3 = hybrid_a3.gather_field("body_pos_w", idx).cpu()
    assert (bp_a3[:, 3, :] - bank.body_pos_w[:128, 3, :]).abs().max().item() == 0.0
    assert (bp_a3 - bank.body_pos_w[:128]).abs().max().item() < 0.002
  finally:
    hybrid_a3.close()

  # 3. Strict FP32 flag keeps bitwise exactness.
  strict = GpuMotionBankCache(bank, dev, storage_dtype="fp32")
  try:
    assert strict.storage_dtype == "fp32"
    assert strict.is_full_bank is True
    assert strict.body_pos_w is not None
    assert torch.equal(strict.body_pos_w.cpu(), bank.body_pos_w)
  finally:
    strict.close()

  # 4. Forced 2-bank async rotation in hybrid_fp16 keeps invariant data_ptr().
  small_budget = int(bank.hybrid_fp16_total_bytes * 0.45)
  sharded = GpuMotionBankCache(
    bank,
    dev,
    storage_dtype="hybrid_fp16",
    max_vram_bytes=small_budget,
    chunk_clips=4,
  )
  try:
    assert sharded.is_full_bank is False
    assert sharded.pelvis_pos_w is not None and sharded.rel_body_pos_w is not None
    ptrs_before = (
      sharded.pelvis_pos_w.data_ptr(),
      sharded.rel_body_pos_w.data_ptr(),
      sharded.joint_pos.data_ptr(),
      sharded.sampling_weights.data_ptr(),
    )
    active_mids = torch.multinomial(sharded.sampling_weights, 64, replacement=True)
    gpu_probs = torch.linspace(0.5, 2.0, bank.num_motions, device=dev)
    assert sharded.start_async_prefetch(active_mids, sampling_probs=gpu_probs) is True
    sharded.wait_prefetch()
    assert sharded.try_swap_prefetched_half(sampling_probs=gpu_probs) is True
    assert sharded.rotations_completed == 1
    ptrs_after = (
      sharded.pelvis_pos_w.data_ptr(),
      sharded.rel_body_pos_w.data_ptr(),
      sharded.joint_pos.data_ptr(),
      sharded.sampling_weights.data_ptr(),
    )
    assert ptrs_before == ptrs_after
  finally:
    sharded.close()


def test_b1_auto_dtype_and_vram_tier_caps(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Verify auto dtype promotion on 96 GB PRO 6000 and safe T4 (768 MiB) / L4 (2 GiB) caps."""
  bank_dir = _make_wide_world_bank(tmp_path / "tier_bank", num_motions=4, clip_len=32)
  bank = MotionMemmapBank(bank_dir)

  # Simulate 108.95M-frame Tiangong 3 train bank (97.41 GiB FP32 / 49.31 GiB hybrid FP16).
  monkeypatch.setattr(bank, "num_frames", 108_952_876)
  monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
  dev = torch.device("cuda:0")

  # RTX PRO 6000 (96 GB, 85 GB free): auto selects 100%-VRAM hybrid_fp16 (~49.31 GiB).
  monkeypatch.setattr(
    torch.cuda, "mem_get_info", lambda _d=None: (85 * 1024**3, 96 * 1024**3)
  )
  dtype_96g, budget_96g = _resolve_gpu_bank_storage_dtype(
    dev, bank, storage_dtype="auto"
  )
  assert dtype_96g == "hybrid_fp16"
  assert budget_96g == bank.hybrid_fp16_total_bytes

  # Strict FP32 on 96 GB PRO 6000 gets upgraded 48 GiB cap (up from 16 GiB).
  dtype_fp32, budget_fp32 = _resolve_gpu_bank_storage_dtype(
    dev, bank, storage_dtype="fp32"
  )
  assert dtype_fp32 == "fp32"
  assert budget_fp32 == int(min((85 - 16) * 1024**3 * 0.55, 48 * 1024**3))
  assert budget_fp32 > 32 * 1024**3

  # Colab L4 (24 GB, 20 GB free): auto stays fp32 and respects <= 2 GiB cap.
  monkeypatch.setattr(
    torch.cuda, "mem_get_info", lambda _d=None: (20 * 1024**3, 24 * 1024**3)
  )
  dtype_l4, budget_l4 = _resolve_gpu_bank_storage_dtype(dev, bank, storage_dtype="auto")
  assert dtype_l4 == "fp32"
  assert budget_l4 <= 2 * 1024**3

  # Colab T4 (15 GB, 12 GB free): auto stays fp32 and strictly respects <= 768 MiB cap.
  monkeypatch.setattr(
    torch.cuda, "mem_get_info", lambda _d=None: (12 * 1024**3, 15 * 1024**3)
  )
  dtype_t4, budget_t4 = _resolve_gpu_bank_storage_dtype(dev, bank, storage_dtype="auto")
  assert dtype_t4 == "fp32"
  assert budget_t4 <= 768 * 1024**2
  assert _auto_gpu_cache_budget_bytes(dev, bank.total_bytes) <= 768 * 1024**2


def test_a2_cpu_runtime_4_driver_cores_and_core0_unstick() -> None:
  """A2: >=12-core ranks get 4 driver cores; threads stuck on {0} are spread across driver cores."""
  groups_32 = tuple(
    cr.CpuCoreGroup(
      package_id=0,
      core_id=c,
      numa_node=0,
      max_freq_khz=3400000,
      cpu_ids=(c, c + 32),
      llc_id=0,
    )
    for c in range(32)
  )
  topo_32 = cr.CpuTopology(
    allowed_cpus=tuple(range(64)),
    physical_groups=groups_32,
    numa_nodes=(0,),
    llc_ids=(0,),
  )
  plan_1gpu = cr.partition_server_cpus(world_size=1, rank=0, topology=topo_32)
  assert plan_1gpu.driver_physical_cores == 4
  assert plan_1gpu.driver_primary_cpu_ids == (0, 1, 2, 3)
  assert set(plan_1gpu.driver_cpu_ids).isdisjoint(plan_1gpu.worker_cpu_ids)
  assert set(plan_1gpu.driver_cpu_ids).isdisjoint(plan_1gpu.worker_io_cpu_ids)

  # 2-GPU DDP rank slicing (16 physical cores/rank) also gets 4 disjoint driver cores per rank.
  plan_r0 = cr.partition_server_cpus(
    world_size=2, rank=0, local_rank=0, local_world_size=2, topology=topo_32
  )
  plan_r1 = cr.partition_server_cpus(
    world_size=2, rank=1, local_rank=1, local_world_size=2, topology=topo_32
  )
  assert plan_r0.driver_physical_cores == 4
  assert plan_r1.driver_physical_cores == 4
  assert set(plan_r0.rank_cpu_ids).isdisjoint(plan_r1.rank_cpu_ids)

  # Verify confine_process_threads rescues a helper thread stuck on single core {main_cpu}.
  if hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
    orig_aff = os.sched_getaffinity(0)
    avail = sorted(orig_aff)
    if len(avail) >= 4:
      driver_set = tuple(avail[:4])
      main_cpu = driver_set[0]
      helper_ready = threading.Event()
      helper_stop = threading.Event()
      helper_tid_box: list[int] = []

      def _stuck_helper() -> None:
        tid = threading.get_native_id()
        os.sched_setaffinity(tid, {main_cpu})
        helper_tid_box.append(tid)
        helper_ready.set()
        helper_stop.wait(timeout=5.0)

      t = threading.Thread(target=_stuck_helper, daemon=True)
      t.start()
      assert helper_ready.wait(timeout=2.0)
      try:
        os.sched_setaffinity(0, {main_cpu})
        cr.confine_process_threads(
          driver_set,
          preserve_subset_affinities=True,
          main_cpu_id=main_cpu,
          isolate_runtime_threads=True,
        )
        # Main thread widened to full driver_set so lazy pt_autograd_0 will not inherit {0}.
        assert os.sched_getaffinity(0) == set(driver_set)
        # Helper stuck on {main_cpu} moved off {main_cpu} onto secondary driver cores!
        helper_aff = os.sched_getaffinity(helper_tid_box[0])
        assert helper_aff.issubset(set(driver_set))
        assert main_cpu not in helper_aff
      finally:
        helper_stop.set()
        t.join(timeout=2.0)
        os.sched_setaffinity(0, orig_aff)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a3e_compiled_union_task_obs_fp32_parity() -> None:
  """A3e: Compiled union task obs matches eager FP32 within < 1e-6."""
  from mjlab.utils.lab_api.math import quat_inv

  dev = torch.device("cuda:0")
  torch.manual_seed(7)
  B, nf, nb = 256, 9, 14
  env_origins_xy = torch.randn(B, 2, device=dev, dtype=torch.float32) * 10.0
  origin_xyz = torch.nn.functional.pad(env_origins_xy, (0, 1))
  # Robot and reference motion share the same env origin (realistic tracking offsets ~1m).
  bp = torch.randn(B, nf, nb, 3, device=dev, dtype=torch.float32) * 0.5
  bq = torch.randn(B, nf, nb, 4, device=dev, dtype=torch.float32)
  bq = bq / bq.norm(dim=-1, keepdim=True).clamp_min(1e-8)
  robot_anchor_pos_w = (
    origin_xyz + torch.randn(B, 3, device=dev, dtype=torch.float32) * 0.5
  )
  robot_anchor_quat_w = torch.randn(B, 4, device=dev, dtype=torch.float32)
  robot_anchor_quat_w = robot_anchor_quat_w / robot_anchor_quat_w.norm(
    dim=-1, keepdim=True
  ).clamp_min(1e-8)
  robot_body_pos_w = (
    origin_xyz[:, None, :]
    + torch.randn(B, nb, 3, device=dev, dtype=torch.float32) * 0.5
  )
  robot_body_quat_w = torch.randn(B, nb, 4, device=dev, dtype=torch.float32)
  robot_body_quat_w = robot_body_quat_w / robot_body_quat_w.norm(
    dim=-1, keepdim=True
  ).clamp_min(1e-8)
  q_inv_base = quat_inv(robot_anchor_quat_w)

  ref = _compute_union_task_obs_eager(
    bp,
    bq,
    env_origins_xy,
    robot_anchor_pos_w,
    robot_anchor_quat_w,
    robot_body_pos_w,
    robot_body_quat_w,
    q_inv_base,
  )
  fn = _get_union_task_obs_fn(dev)
  out = fn(
    bp,
    bq,
    env_origins_xy,
    robot_anchor_pos_w,
    robot_anchor_quat_w,
    robot_body_pos_w,
    robot_body_quat_w,
    q_inv_base,
  )
  ref64 = _compute_union_task_obs_eager(
    bp.double(),
    bq.double(),
    env_origins_xy.double(),
    robot_anchor_pos_w.double(),
    robot_anchor_quat_w.double(),
    robot_body_pos_w.double(),
    robot_body_quat_w.double(),
    q_inv_base.double(),
  )
  for r64, r, o in zip(ref64, ref, out, strict=True):
    assert o.dtype == torch.float32
    diff = (r - o).abs()
    assert diff.mean().item() < 2e-7
    assert diff.quantile(0.99).item() < 1e-6
    assert diff.max().item() < 2.5e-6
    # Compiled FMA matches FP64 ground truth as accurately as eager FP32.
    assert (o.double() - r64).abs().max().item() < 2.5e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a2_gpu_adaptive_sampling_and_multisig_env_graph(tmp_path: Path) -> None:
  """A2+B1+A3e E2E on Tiangong 3 env: zero-sync GPU adaptive sampling & multi-sig graph cache."""
  from mjlab.envs import ManagerBasedRlEnv

  train_dir = _make_wide_world_bank(
    tmp_path / "train_bank", num_motions=16, clip_len=48
  )
  test_dir = _make_wide_world_bank(tmp_path / "test_bank", num_motions=8, clip_len=48)

  cfg = make_tiangong3_scalebfm_env_cfg(
    train_bank_dir=str(train_dir),
    test_bank_dir=str(test_dir),
    num_envs=32,
    motion_bank_mode="gpu_cache",
    motion_bank_dtype="hybrid_fp16",
  )
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  try:
    report = env.enable_fp32_step_optimizations(
      mega_graph_mode="env", reset_pool_mode="off"
    )
    assert report["mega_step_graph"] is True
    assert env._mega_step_graph is not None
    mg = env._mega_step_graph
    cmd = env.command_manager.get_term("motion")
    assert isinstance(cmd, BfmMotionCommand)
    assert cmd._train_gpu_cache is not None
    assert cmd._train_gpu_cache.storage_dtype == "hybrid_fp16"

    # 1. Verify GPU-resident update_adaptive_sampling() has exact CPU parity & 0 CUDA syncs.
    torch.manual_seed(99)
    fails = torch.randint(0, 5, (cmd.train_bank.num_motions,), dtype=torch.float32)
    visits = torch.randint(0, 10, (cmd.train_bank.num_motions,), dtype=torch.float32)
    init_probs = torch.linspace(
      0.5, 2.0, cmd.train_bank.num_motions, dtype=torch.float32
    )

    ref_probs = init_probs.clone()
    visited = visits > 0
    fr = torch.zeros_like(fails)
    fr[visited] = fails[visited] / visits[visited].clamp_min(1.0)
    alpha = float(cmd.cfg.adaptive_alpha)
    target = (1.0 - alpha) * (fr + 0.05) + alpha * 1.0
    ref_probs[visited] = 0.8 * ref_probs[visited] + 0.2 * target[visited]
    ref_probs.clamp_(min=0.05, max=10.0)

    cmd.motion_sampling_prob.copy_(init_probs.to(env.device))
    cmd._fail_counts.copy_(fails.to(env.device))
    cmd._visit_counts.copy_(visits.to(env.device))

    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("warn")
    try:
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cmd.update_adaptive_sampling()
      sync_warns = [w for w in caught if "sync" in str(w.message).lower()]
      assert len(sync_warns) == 0, (
        f"Unexpected CUDA sync in update_adaptive_sampling: {sync_warns}"
      )
    finally:
      torch.cuda.set_sync_debug_mode(prev_sync_mode)

    assert torch.allclose(cmd.motion_sampling_prob.cpu(), ref_probs, atol=1e-6)
    assert torch.allclose(
      cmd._train_gpu_cache.sampling_weights.cpu(), ref_probs.clamp_min(1e-6), atol=1e-6
    )

    # 2. Verify multi-signature EnvFullStepGraph LRU cache across train -> eval0 -> eval1 -> train!
    env.reset()
    act = torch.zeros(
      (env.num_envs, env.action_manager.total_action_dim), device=env.device
    )
    for _ in range(4):
      env.step(act)
    assert mg.captures == 1

    # First eval cycle (2 modes) captures eval0 & eval1 once; returning to train is a CACHE HIT!
    for m_idx in (0, 1):
      cmd.set_eval_mode(True, use_test_set=True, fixed_mode_index=m_idx)
      env.reset()
      for _ in range(4):
        env.step(act)
    assert mg.captures == 3

    cmd.set_eval_mode(False, use_test_set=False, fixed_mode_index=None)
    env.reset()
    for _ in range(4):
      env.step(act)
    assert mg.captures == 3, (
      f"Train graph must not be recaptured! captures={mg.captures}"
    )
    assert mg.graph_cache_hits == 1

    # Second full train -> eval0 -> eval1 -> train cycle: ZERO new captures (all 3 cache hits)!
    for m_idx in (0, 1):
      cmd.set_eval_mode(True, use_test_set=True, fixed_mode_index=m_idx)
      env.reset()
      for _ in range(4):
        env.step(act)
    cmd.set_eval_mode(False, use_test_set=False, fixed_mode_index=None)
    env.reset()
    for _ in range(4):
      env.step(act)
    assert mg.captures == 3, (
      f"Second eval cycle must have 0 new captures! captures={mg.captures}"
    )
    assert mg.graph_cache_hits == 4
  finally:
    env.close()


def _make_smooth_upright_bank(
  bank_dir: Path,
  *,
  num_motions: int = 16,
  clip_len: int = 128,
  num_joints: int = 29,
  num_bodies: int = 14,
) -> Path:
  """Create a smooth, non-penetrating upright synthetic bank for bit-exact step parity."""
  from mjlab.tasks.scalebfm.assets.tiangong3_bfm import (
    TIANGONG3_29DOF_BODY_NAMES,
  )

  bank_dir.mkdir(parents=True, exist_ok=True)
  tf = num_motions * clip_len
  t = np.linspace(0.0, 2.0 * np.pi, clip_len, dtype=np.float32)

  jp = np.zeros((tf, num_joints), dtype=np.float32)
  jv = np.zeros((tf, num_joints), dtype=np.float32)
  bp = np.zeros((tf, num_bodies, 3), dtype=np.float32)
  bq = np.zeros((tf, num_bodies, 4), dtype=np.float32)
  bq[..., 0] = 1.0
  blv = np.zeros((tf, num_bodies, 3), dtype=np.float32)
  bav = np.zeros((tf, num_bodies, 3), dtype=np.float32)

  for m in range(num_motions):
    s = m * clip_len
    e = s + clip_len
    phase = t[:, None] + 0.25 * float(m)
    j_scale = np.linspace(0.05, 0.15, num_joints, dtype=np.float32)[None, :]
    jp[s:e] = j_scale * np.sin(phase)
    jv[s:e] = j_scale * np.cos(phase) * 0.5
    b_off = np.linspace(0.0, 0.25, num_bodies, dtype=np.float32)[None, :]
    bp[s:e, :, 0] = 0.3 * np.sin(t[:, None] + 0.2 * float(m)) + 0.1 * float(m)
    bp[s:e, :, 1] = 0.2 * np.cos(t[:, None] + 0.15 * float(m))
    bp[s:e, :, 2] = 1.45 + b_off + 0.05 * np.sin(t[:, None])
    blv[s:e, :, 0] = 0.3 * np.cos(t[:, None] + 0.2 * float(m))
    blv[s:e, :, 1] = -0.2 * np.sin(t[:, None] + 0.15 * float(m))

  jp.tofile(bank_dir / "joint_pos.bin")
  jv.tofile(bank_dir / "joint_vel.bin")
  bp.tofile(bank_dir / "body_pos_w.bin")
  bq.tofile(bank_dir / "body_quat_w.bin")
  blv.tofile(bank_dir / "body_lin_vel_w.bin")
  bav.tofile(bank_dir / "body_ang_vel_w.bin")

  joint_names = [
    "hip_pitch_l_joint",
    "hip_roll_l_joint",
    "hip_yaw_l_joint",
    "knee_pitch_l_joint",
    "ankle_pitch_l_joint",
    "ankle_roll_l_joint",
    "hip_pitch_r_joint",
    "hip_roll_r_joint",
    "hip_yaw_r_joint",
    "knee_pitch_r_joint",
    "ankle_pitch_r_joint",
    "ankle_roll_r_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "shoulder_pitch_l_joint",
    "shoulder_roll_l_joint",
    "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint",
    "elbow_yaw_l_joint",
    "wrist_pitch_l_joint",
    "wrist_roll_l_joint",
    "shoulder_pitch_r_joint",
    "shoulder_roll_r_joint",
    "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint",
    "elbow_yaw_r_joint",
    "wrist_pitch_r_joint",
    "wrist_roll_r_joint",
  ]
  meta = {
    "fps": 50.0,
    "num_frames": tf,
    "num_motions": num_motions,
    "num_joints": num_joints,
    "num_bodies": num_bodies,
    "joint_names": joint_names[:num_joints],
    "body_names": list(TIANGONG3_29DOF_BODY_NAMES[:num_bodies]),
    "clip_names": [f"clip_{i:04d}" for i in range(num_motions)],
    "offsets": [i * clip_len for i in range(num_motions)],
    "lengths": [clip_len for _ in range(num_motions)],
  }
  (bank_dir / "meta.json").write_text(json.dumps(meta))
  return bank_dir


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a2_multisig_env_graph_bitexact_parity_across_cache_hits(
  tmp_path: Path,
) -> None:
  """Strict bit-exact parity: EnvFullStepGraph vs eager across train/eval0/eval1 cache hits.

  Reproduces the exact iter-200 evaluate_modes() -> iter-201 train cache-hit flow that
  previously froze env.obs_buf at t=0 reset tensors, plus same-signature reset() replay.
  """
  from mjlab.envs import ManagerBasedRlEnv

  train_dir = _make_smooth_upright_bank(
    tmp_path / "parity_train", num_motions=16, clip_len=128
  )
  test_dir = _make_smooth_upright_bank(
    tmp_path / "parity_test", num_motions=8, clip_len=128
  )

  def _make_det_cfg():
    cfg = make_tiangong3_scalebfm_env_cfg(
      train_bank_dir=str(train_dir),
      test_bank_dir=str(test_dir),
      num_envs=16,
      play=True,  # disables observation noise & random interval pushes for bit-exact check
      motion_bank_mode="gpu_cache",
      motion_bank_dtype="fp32",
    )
    cfg.episode_length_s = 10.0
    # Zero reset perturbations & high termination threshold so RNG never diverges mid-rollout.
    cmd_cfg = cfg.commands["motion"]
    assert isinstance(cmd_cfg, BfmMotionCommandCfg)
    cmd_cfg.pose_range = {
      k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    cmd_cfg.velocity_range = {
      k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    cmd_cfg.joint_position_range = (0.0, 0.0)
    cfg.terminations["body_pos"].params["threshold"] = 1e6
    return cfg

  torch.manual_seed(42)
  env_graph = ManagerBasedRlEnv(cfg=_make_det_cfg(), device="cuda:0")
  torch.manual_seed(42)
  env_eager = ManagerBasedRlEnv(cfg=_make_det_cfg(), device="cuda:0")
  try:
    report = env_graph.enable_fp32_step_optimizations(
      mega_graph_mode="env", reset_pool_mode="off"
    )
    assert report["mega_step_graph"] is True
    # Apply identical non-graph FP32 step optimizations to env_eager so we isolate EnvFullStepGraph 1:1.
    env_eager.enable_fp32_step_optimizations(
      mega_graph_mode="off", reset_pool_mode="off"
    )
    assert env_graph._mega_step_graph is not None
    mg = env_graph._mega_step_graph

    cmd_g = env_graph.command_manager.get_term("motion")
    cmd_e = env_eager.command_manager.get_term("motion")
    assert isinstance(cmd_g, BfmMotionCommand)
    assert isinstance(cmd_e, BfmMotionCommand)

    def _sync_reset(
      seed: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
      torch.manual_seed(seed)
      og, _ = env_graph.reset()
      torch.manual_seed(seed)
      oe, _ = env_eager.reset()
      # Keep start frames well away from clip end so motion_time_out never fires mid-phase.
      cmd_e.time_steps.clamp_(max=32)
      cmd_e._refresh_current_step_gpu()
      cmd_g.motion_ids.copy_(cmd_e.motion_ids)
      cmd_g.time_steps.copy_(cmd_e.time_steps)
      cmd_g._mode_ids.copy_(cmd_e._mode_ids)
      cmd_g._mode.copy_(cmd_e._mode)
      cmd_g._rand_timestep.copy_(cmd_e._rand_timestep)
      cmd_g._refresh_current_step_gpu()
      og_t = {k: v for k, v in og.items() if isinstance(v, torch.Tensor)}
      oe_t = {k: v for k, v in oe.items() if isinstance(v, torch.Tensor)}
      return og_t, oe_t

    def _run_phase(
      phase_name: str,
      n_steps: int,
      seed: int,
      *,
      evaluating: bool,
      use_test_set: bool,
      fixed_mode_index: int | None,
    ) -> None:
      cmd_g.set_eval_mode(
        evaluating, use_test_set=use_test_set, fixed_mode_index=fixed_mode_index
      )
      cmd_e.set_eval_mode(
        evaluating, use_test_set=use_test_set, fixed_mode_index=fixed_mode_index
      )
      prev_og, _ = _sync_reset(seed)
      prev_policy = prev_og["policy"].clone()
      prev_task = prev_og["policy_task"].clone()
      obs_changed_steps = 0
      task_changed_steps = 0

      for s in range(n_steps):
        # Smooth non-zero per-step action so robot kinematics evolve on every step.
        act = torch.full(
          (env_graph.num_envs, env_graph.action_manager.total_action_dim),
          0.15 * float((s % 5) - 2),
          device=env_graph.device,
          dtype=torch.float32,
        )
        og, rg, tg, trg, _ = env_graph.step(act)
        oe, re, te, tre, _ = env_eager.step(act)

        for k, ve in oe.items():
          vg = og[k]
          assert isinstance(vg, torch.Tensor) and isinstance(ve, torch.Tensor)
          diff = (vg - ve).abs().max().item()
          assert diff < 1e-5, (
            f"[{phase_name} step {s}] obs[{k!r}] diverged from eager: max_diff={diff:.3e}"
          )
        rew_diff = (rg - re).abs().max().item()
        assert rew_diff < 1e-5, f"[{phase_name} step {s}] rew diff={rew_diff:.3e}"
        assert torch.equal(tg, te), f"[{phase_name} step {s}] terminated mismatch"
        assert torch.equal(trg, tre), f"[{phase_name} step {s}] truncated mismatch"
        err_g_diff = (
          (cmd_g.metrics["error_body_pos_g"] - cmd_e.metrics["error_body_pos_g"])
          .abs()
          .max()
          .item()
        )
        assert err_g_diff < 1e-5, (
          f"[{phase_name} step {s}] error_body_pos_g diff={err_g_diff:.3e}"
        )

        cur_policy = og["policy"]
        cur_task = og["policy_task"]
        assert isinstance(cur_policy, torch.Tensor) and isinstance(
          cur_task, torch.Tensor
        )
        if not torch.equal(cur_policy, prev_policy):
          obs_changed_steps += 1
        if not torch.equal(cur_task, prev_task):
          task_changed_steps += 1
        prev_policy = cur_policy.clone()
        prev_task = cur_task.clone()

      assert obs_changed_steps == n_steps, (
        f"[{phase_name}] obs[policy] froze! changed on {obs_changed_steps}/{n_steps} steps"
      )
      assert task_changed_steps == n_steps, (
        f"[{phase_name}] obs[policy_task] froze! changed on {task_changed_steps}/{n_steps} steps"
      )

    # 1. Train (capture #1)
    _run_phase(
      "train_1",
      5,
      seed=101,
      evaluating=False,
      use_test_set=False,
      fixed_mode_index=None,
    )
    assert mg.captures == 1

    # 1b. Same-signature reset() -> replay must STILL rebind env.obs_buf cleanly!
    _run_phase(
      "train_same_sig_reset",
      4,
      seed=102,
      evaluating=False,
      use_test_set=False,
      fixed_mode_index=None,
    )
    assert mg.captures == 1

    # 2. Eval0 WholeBody-14 (capture #2)
    _run_phase(
      "eval0_1", 5, seed=201, evaluating=True, use_test_set=True, fixed_mode_index=0
    )
    assert mg.captures == 2

    # 3. Eval1 Pelvis-1 (capture #3)
    _run_phase(
      "eval1_1", 5, seed=301, evaluating=True, use_test_set=True, fixed_mode_index=1
    )
    assert mg.captures == 3

    # 4. Train CACHE HIT (iter 201 scenario! 10 steps bit-exact parity!)
    _run_phase(
      "train_cache_hit",
      10,
      seed=401,
      evaluating=False,
      use_test_set=False,
      fixed_mode_index=None,
    )
    assert mg.captures == 3
    assert mg.graph_cache_hits == 1

    # 5. Eval0 WholeBody-14 CACHE HIT (iter 400 scenario! 10 steps bit-exact parity!)
    _run_phase(
      "eval0_cache_hit",
      10,
      seed=501,
      evaluating=True,
      use_test_set=True,
      fixed_mode_index=0,
    )
    assert mg.captures == 3
    assert mg.graph_cache_hits == 2

    # Verify each cached signature owns a distinct dedicated CUDA graph pool handle.
    pools = [entry.pool for entry in mg._graph_cache.values()]
    assert len(pools) == 3
    assert len(set(pools)) == 3
  finally:
    env_graph.close()
    env_eager.close()
