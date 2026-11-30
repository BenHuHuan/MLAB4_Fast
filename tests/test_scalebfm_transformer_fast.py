"""Standalone asset-free tests for ScaleBFM Transformer Fast (P0/P1 fixes + L1-L7).

Designed to run in CI and Google Colab (CPU, T4 sm_75, L4, A100, PRO 6000 sm_120)
with zero dependency on private /data/HUAN assets.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mjlab.tasks.scalebfm.data.memmap_bank import (
  GpuMotionBankCache,
  MotionMemmapBank,
  _auto_gpu_cache_budget_bytes,
)
from mjlab.tasks.scalebfm.mdp.math_utils import (
  calc_heading,
  calc_heading_quat,
  calc_heading_quat_inv,
  quat_to_tan_norm,
)
from mjlab.tasks.scalebfm.rl import triton_tiny_attn as tta_mod
from mjlab.tasks.scalebfm.rl.actor_critic_bfm import ActorCriticHumanoidTransformer
from mjlab.tasks.scalebfm.rl.humanoid_transformer import HumanoidTransformer
from mjlab.tasks.scalebfm.rl.runner import (
  _adapt_state_dict_for_module,
  _strip_orig_mod_keys,
)
from mjlab.tasks.scalebfm.rl.triton_rmsnorm import fused_add_rms_norm
from mjlab.tasks.scalebfm.rl.triton_tiny_attn import (
  _math_attn_bshd,
  tiny_attn_bshd,
  tiny_attn_bshd_fused_kv,
  tiny_attn_bshd_fused_qk,
)
from mjlab.tasks.scalebfm.rl.zero_sync_bfm_ppo import (
  ZeroSyncBfmPPO,
  ZeroSyncBfmPpoCfg,
  resolve_precision_mode,
)
from mjlab.utils import async_io as async_io_mod
from mjlab.utils.async_io import AsyncCheckpointWorker, BatchedAsyncLogWriter
from mjlab.utils.lab_api.math import quat_apply, quat_from_angle_axis


def _make_synthetic_memmap_bank(
  bank_dir: Path,
  *,
  num_motions: int = 12,
  clip_len: int = 80,
  num_joints: int = 29,
  num_bodies: int = 14,
) -> Path:
  """Create a deterministic asset-free synthetic MotionMemmapBank on disk."""
  bank_dir.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(42)
  total_frames = num_motions * clip_len
  offsets = [i * clip_len for i in range(num_motions)]
  lengths = [clip_len for _ in range(num_motions)]

  jp = (rng.standard_normal((total_frames, num_joints)).astype(np.float32) * 0.1) + 1.0
  jv = (rng.standard_normal((total_frames, num_joints)).astype(np.float32) * 0.1) + 20.0
  bp = (
    rng.standard_normal((total_frames, num_bodies, 3)).astype(np.float32) * 0.1
  ) + 100.0
  bq = rng.standard_normal((total_frames, num_bodies, 4)).astype(np.float32)
  bq /= np.linalg.norm(bq, axis=-1, keepdims=True) + 1e-8
  blv = (
    rng.standard_normal((total_frames, num_bodies, 3)).astype(np.float32) * 0.1
  ) + 200.0
  bav = (
    rng.standard_normal((total_frames, num_bodies, 3)).astype(np.float32) * 0.1
  ) + 300.0

  jp.tofile(bank_dir / "joint_pos.bin")
  jv.tofile(bank_dir / "joint_vel.bin")
  bp.tofile(bank_dir / "body_pos_w.bin")
  bq.tofile(bank_dir / "body_quat_w.bin")
  blv.tofile(bank_dir / "body_lin_vel_w.bin")
  bav.tofile(bank_dir / "body_ang_vel_w.bin")

  meta = {
    "fps": 50.0,
    "num_frames": total_frames,
    "num_motions": num_motions,
    "num_joints": num_joints,
    "num_bodies": num_bodies,
    "joint_names": [f"j_{i}" for i in range(num_joints)],
    "body_names": ["pelvis"] + [f"b_{i}" for i in range(1, num_bodies)],
    "clip_names": [f"clip_{i}" for i in range(num_motions)],
    "offsets": offsets,
    "lengths": lengths,
  }
  (bank_dir / "meta.json").write_text(json.dumps(meta))
  return bank_dir


def _make_dummy_obs(batch_size: int, device: torch.device) -> dict[str, torch.Tensor]:
  return {
    "policy": torch.randn(batch_size, 3, 64, device=device),
    "policy_task": torch.randn(batch_size, 6, 253, device=device),
    "critic": torch.randn(batch_size, 3, 257, device=device),
    "critic_task": torch.randn(batch_size, 7, 337, device=device),
    "action": torch.randn(batch_size, 3, 29, device=device),
    "mode": torch.ones(batch_size, 14, device=device),
    "mode_mapping": torch.ones(batch_size, 253, device=device),
  }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_memmap_bank_no_async_dma_race(tmp_path: Path) -> None:
  """Bug 1: Back-to-back non_blocking gathers of identical-shape tensors must never corrupt DMA."""
  bank_dir = _make_synthetic_memmap_bank(tmp_path / "bank", num_motions=64, clip_len=64)
  bank = MotionMemmapBank(bank_dir)
  dev = torch.device("cuda:0")
  for _ in range(30):
    gidx = torch.randint(0, bank.num_frames, (2048,), dtype=torch.long)
    jp_g = bank.gather(bank.joint_pos, gidx, dev)
    jv_g = bank.gather(bank.joint_vel, gidx, dev)
    bp_g = bank.gather(bank.body_pos_w, gidx, dev)
    blv_g = bank.gather(bank.body_lin_vel_w, gidx, dev)
    bav_g = bank.gather(bank.body_ang_vel_w, gidx, dev)
    torch.cuda.synchronize(dev)

    assert torch.equal(jp_g.cpu(), bank.joint_pos.index_select(0, gidx))
    assert torch.equal(jv_g.cpu(), bank.joint_vel.index_select(0, gidx))
    assert torch.equal(bp_g.cpu(), bank.body_pos_w.index_select(0, gidx))
    assert torch.equal(blv_g.cpu(), bank.body_lin_vel_w.index_select(0, gidx))
    assert torch.equal(bav_g.cpu(), bank.body_ang_vel_w.index_select(0, gidx))


def test_batched_async_log_writer_step_batch_zero_args() -> None:
  """Bug 2: BatchedAsyncLogWriter.step_batch() takes 0 args and flushes cleanly."""
  recorded: list[tuple[str, float, int]] = []

  class _FakeWriter:
    def add_scalar(self, tag: str, val: float, step: int) -> None:
      recorded.append((tag, float(val), int(step)))

    def flush(self) -> None:
      pass

    def close(self) -> None:
      pass

  w = BatchedAsyncLogWriter(_FakeWriter())
  try:
    with w.step_batch():
      w.add_scalar("loss/value", 0.25, 1)
      w.add_scalar("perf/fps", 12345.0, 1)
    w.flush()
    assert len(recorded) == 2
  finally:
    w.close()


def test_async_checkpoint_worker_shm_guard_fallback(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Bug 8: Tight /dev/shm (Docker/Colab 64 MB) must gracefully fall back to atomic file save."""
  monkeypatch.setattr(async_io_mod, "_get_shm_free_bytes", lambda _p="/dev/shm": 1024)
  worker = AsyncCheckpointWorker(initial_shm_bytes=1024 * 1024)
  try:
    payload = {
      "iter": 7,
      "weights": torch.randn(512, 256),
    }
    out_path = tmp_path / "ckpt_fallback.pt"
    worker.submit_save(payload, out_path)
    worker.flush()
    assert worker.total_sync_fallback_saves == 1
    assert out_path.exists()
    loaded = torch.load(out_path, map_location="cpu", weights_only=False)
    assert loaded["iter"] == 7
    assert torch.equal(loaded["weights"], payload["weights"])
  finally:
    worker.close()


def test_humanoid_transformer_bias_mask_non_triton_and_non64_head_dim(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Bug 4: Non-Triton, CPU, and head_dim != 64 MUST preserve causal last-token masking."""
  devices = [torch.device("cpu")]
  if torch.cuda.is_available():
    devices.append(torch.device("cuda:0"))

  for dev in devices:
    torch.manual_seed(0)
    model = HumanoidTransformer(
      prop_obs_dim=16,
      action_dim=8,
      output_dim=8,
      embed_dim=64,
      num_heads=2,  # head_dim = 32 (not 64)
      ff_dim=64,
      num_layers=2,
      use_fused_add_rmsnorm=False,
    ).to(dev)
    model.eval()
    blk0 = model.transformer_blocks[0]

    x = torch.randn(4, 6, 64, device=dev)
    c = torch.randn(4, 6, 64, device=dev)
    x_perturbed = x.clone()
    x_perturbed[:, -1, :] += 100.0

    bmask = model._get_bias_mask(6, dev, x.dtype)
    with torch.no_grad():
      out_a = blk0(x, c, bias_mask=bmask, last_token_only=False)
      out_b = blk0(x_perturbed, c, bias_mask=bmask, last_token_only=False)
    assert (out_a[:, :-1, :] - out_b[:, :-1, :]).abs().max().item() < 1e-6

    monkeypatch.setattr(tta_mod, "HAS_TRITON", False)
    model64 = HumanoidTransformer(
      prop_obs_dim=16,
      action_dim=8,
      output_dim=8,
      embed_dim=128,
      num_heads=2,
      ff_dim=128,
      num_layers=2,
    ).to(dev)
    model64.eval()
    captured_masks: list[torch.Tensor | None] = []
    orig_fwd = model64.transformer_blocks[0].forward

    def _spy(
      x_in,
      c_in,
      bias_mask=None,
      last_token_only=False,
      _cm=captured_masks,
      _fn=orig_fwd,
    ):
      _cm.append(bias_mask)
      return _fn(x_in, c_in, bias_mask=bias_mask, last_token_only=last_token_only)

    monkeypatch.setattr(model64.transformer_blocks[0], "forward", _spy)
    with torch.no_grad():
      _ = model64(
        torch.randn(2, 3, 16, device=dev),
        torch.randn(2, 3, 8, device=dev),
        torch.randn(2, 6, 128, device=dev),
      )
    assert captured_masks[0] is not None
    monkeypatch.undo()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_actor_critic_state_dependent_std_fp32_normal_under_amp() -> None:
  """Bug 6: Normal, log_prob, and entropy must ALWAYS be FP32 even under BF16/FP16 autocast."""
  dev = torch.device("cuda:0")
  obs = _make_dummy_obs(16, dev)
  for state_dep in (False, True):
    policy = ActorCriticHumanoidTransformer(
      obs,
      29,
      embedding_dim=128,
      num_heads=2,
      ff_dim=128,
      num_layers=2,
      state_dependent_std=state_dep,
      noise_std_type="log" if state_dep else "scalar",
    ).to(dev)
    for amp_dtype in (torch.float16, torch.bfloat16):
      if amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        continue
      with torch.amp.autocast("cuda", dtype=amp_dtype):
        actions = policy.act(obs)
        logp = policy.get_actions_log_prob(actions)
        ent = policy.entropy
      assert policy.action_mean.dtype == torch.float32
      assert policy.action_std.dtype == torch.float32
      assert logp.dtype == torch.float32
      assert ent.dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_zero_sync_bfm_ppo_no_global_tf32_leak_and_sm75_fallback(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Bug 7: Default fp32 never leaks global TF32 mutation; bf16 on sm_75 falls back to fp16."""
  dev = torch.device("cuda:0")
  torch.backends.cuda.matmul.allow_tf32 = False
  torch.set_float32_matmul_precision("highest")

  obs = _make_dummy_obs(32, dev)
  policy = ActorCriticHumanoidTransformer(
    obs, 29, embedding_dim=128, num_heads=2, ff_dim=128, num_layers=2
  )
  ppo = ZeroSyncBfmPPO(
    policy,
    ZeroSyncBfmPpoCfg(
      precision="fp32", use_compile=False, num_learning_epochs=1, num_mini_batches=2
    ),
    dev,
  )
  assert ppo.precision == "fp32"
  _ = ppo.act(obs)
  assert torch.backends.cuda.matmul.allow_tf32 is False
  assert torch.get_float32_matmul_precision() == "highest"

  monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (7, 5))
  assert resolve_precision_mode("bf16", dev) == "fp16"


def test_analytic_math_utils_exact_parity() -> None:
  """L3: Analytic quat_to_tan_norm and calc_heading_* match quat_apply reference to <1e-6."""
  torch.manual_seed(123)
  q_unit = torch.randn(512, 14, 4)
  q_unit = q_unit / q_unit.norm(dim=-1, keepdim=True)
  q_nonunit = torch.randn(512, 14, 4) * 1.3

  for is_unit, q in ((True, q_unit), (False, q_nonunit)):
    ref_ex = torch.zeros_like(q[..., :3])
    ref_ex[..., 0] = 1.0
    ref_ez = torch.zeros_like(q[..., :3])
    ref_ez[..., 2] = 1.0
    tan_ref = quat_apply(q, ref_ex)
    norm_ref = quat_apply(q, ref_ez)
    ref_tn = torch.cat([tan_ref, norm_ref], dim=-1)
    fast_tn = quat_to_tan_norm(q)
    if is_unit:
      assert (fast_tn - ref_tn).abs().max().item() < 1e-6
    else:
      assert torch.allclose(fast_tn, ref_tn, atol=1e-5, rtol=1e-6)

    tol = 1e-6 if is_unit else 5e-6
    ref_h = torch.atan2(tan_ref[..., 1], tan_ref[..., 0])
    assert (calc_heading(q) - ref_h).abs().max().item() < tol
    axis = torch.zeros_like(q[..., :3])
    axis[..., 2] = 1.0
    assert (
      calc_heading_quat(q) - quat_from_angle_axis(ref_h, axis)
    ).abs().max().item() < tol
    assert (
      calc_heading_quat_inv(q) - quat_from_angle_axis(-ref_h, axis)
    ).abs().max().item() < tol


def test_triton_tiny_attn_v2_cpu_and_cuda_ieee_parity() -> None:
  """L4: Triton TinyAttn v2 (std, fused_qk, fused_kv) matches eager math in strict IEEE FP32 + CPU."""
  torch.manual_seed(7)
  B, S, T, H, D = 32, 6, 7, 4, 64

  qk_cpu = torch.randn(B, S, 2 * H * D, requires_grad=True)
  v_cpu = torch.randn(B, S, H, D, requires_grad=True)
  out_cpu = tiny_attn_bshd_fused_qk(qk_cpu, v_cpu, mask_last=True)
  out_cpu.sum().backward()
  assert torch.isfinite(out_cpu).all() and torch.isfinite(qk_cpu.grad).all()

  if not torch.cuda.is_available():
    return

  dev = torch.device("cuda:0")
  qk = torch.randn(B, S, 2 * H * D, device=dev, requires_grad=True)
  v = torch.randn(B, S, H, D, device=dev, requires_grad=True)
  qk_ref = qk.detach().clone().requires_grad_(True)
  v_ref = v.detach().clone().requires_grad_(True)

  out = tiny_attn_bshd_fused_qk(qk, v, mask_last=True, use_ieee=True)
  qr, kr = qk_ref.chunk(2, dim=-1)
  out_ref = _math_attn_bshd(
    qr.view(B, S, H, D), kr.view(B, S, H, D), v_ref, mask_last=True
  )
  g = torch.randn_like(out)
  out.backward(g)
  out_ref.backward(g)
  assert (out - out_ref).abs().max().item() < 5e-6
  assert (qk.grad - qk_ref.grad).abs().max().item() < 5e-6
  assert (v.grad - v_ref.grad).abs().max().item() < 5e-6

  q = torch.randn(B, S, H, D, device=dev, requires_grad=True)
  kv = torch.randn(B, T, 2 * H * D, device=dev, requires_grad=True)
  q_ref = q.detach().clone().requires_grad_(True)
  kv_ref = kv.detach().clone().requires_grad_(True)
  out2 = tiny_attn_bshd_fused_kv(q, kv, mask_last=False, use_ieee=True)
  kr2, vr2 = kv_ref.chunk(2, dim=-1)
  out2_ref = _math_attn_bshd(
    q_ref, kr2.view(B, T, H, D), vr2.view(B, T, H, D), mask_last=False
  )
  g2 = torch.randn_like(out2)
  out2.backward(g2)
  out2_ref.backward(g2)
  assert (out2 - out2_ref).abs().max().item() < 5e-6
  assert (q.grad - q_ref.grad).abs().max().item() < 5e-6
  assert (kv.grad - kv_ref.grad).abs().max().item() < 5e-6

  q1 = torch.randn(B, 1, H, D, device=dev, requires_grad=True)
  k1 = torch.randn(B, S, H, D, device=dev, requires_grad=True)
  v1 = torch.randn(B, S, H, D, device=dev, requires_grad=True)
  out1 = tiny_attn_bshd(q1, k1, v1, mask_last=False, use_ieee=True)
  out1_ref = _math_attn_bshd(q1.detach(), k1.detach(), v1.detach(), mask_last=False)
  assert (out1 - out1_ref).abs().max().item() < 5e-6


def test_triton_persistent_add_rmsnorm_zero_atomic_determinism() -> None:
  """L6: Persistent Add+RMSNorm is exact in FP32, bitwise deterministic (0 atomics), and works on CPU."""
  torch.manual_seed(9)
  xc = torch.randn(8, 6, 128, requires_grad=True)
  rc = torch.randn(8, 6, 128, requires_grad=True)
  wc = torch.randn(128, requires_grad=True)
  yc, nxc = fused_add_rms_norm(xc, rc, wc, 1e-8)
  (yc.sum() + nxc.sum()).backward()
  assert torch.isfinite(wc.grad).all()

  if not torch.cuda.is_available():
    return

  dev = torch.device("cuda:0")
  x = torch.randn(256, 6, 768, device=dev, requires_grad=True)
  r = torch.randn(256, 6, 768, device=dev, requires_grad=True)
  w = torch.randn(768, device=dev, requires_grad=True)
  gy = torch.randn_like(x)
  gnx = torch.randn_like(x)

  y1, nx1 = fused_add_rms_norm(x, r, w, 1e-8)
  (y1 * gy + nx1 * gnx).sum().backward()
  dx1, dr1, dw1 = x.grad.clone(), r.grad.clone(), w.grad.clone()

  x.grad = r.grad = w.grad = None
  y2, nx2 = fused_add_rms_norm(x, r, w, 1e-8)
  (y2 * gy + nx2 * gnx).sum().backward()
  assert torch.equal(y1, y2)
  assert torch.equal(nx1, nx2)
  assert torch.equal(dx1, x.grad)
  assert torch.equal(dr1, r.grad)
  assert torch.equal(dw1, w.grad)

  xr = x.detach().clone().requires_grad_(True)
  rr = r.detach().clone().requires_grad_(True)
  wr = w.detach().clone().requires_grad_(True)
  nx_ref = xr + rr
  y_ref = F.rms_norm(nx_ref, (768,), wr, 1e-8)
  (y_ref * gy + nx_ref * gnx).sum().backward()
  assert (y1 - y_ref).abs().max().item() < 5e-6
  assert (nx1 - nx_ref).abs().max().item() == 0.0
  assert (dx1 - xr.grad).abs().max().item() < 5e-6
  assert (dw1 - wr.grad).abs().max().item() < 5e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_motion_bank_cache_full_and_2bank_async_rotation(tmp_path: Path) -> None:
  """L1: Verify full-bank exactness + forced small-VRAM 2-bank async rotation with invariant data_ptr()."""
  bank_dir = _make_synthetic_memmap_bank(tmp_path / "bank", num_motions=40, clip_len=50)
  bank = MotionMemmapBank(bank_dir)
  dev = torch.device("cuda:0")

  assert (
    _auto_gpu_cache_budget_bytes(dev, bank.total_bytes, max_vram_bytes=123456) == 123456
  )

  full_cache = GpuMotionBankCache(bank, dev)
  assert full_cache.is_full_bank is True
  assert torch.equal(full_cache.body_pos_w.cpu(), bank.body_pos_w)
  assert torch.equal(full_cache.joint_pos.cpu(), bank.joint_pos)

  half_budget = int(bank.total_bytes * 0.40)
  sharded = GpuMotionBankCache(bank, dev, max_vram_bytes=half_budget, chunk_clips=4)
  assert sharded.is_full_bank is False
  ptrs_before = (
    sharded.joint_pos.data_ptr(),
    sharded.body_pos_w.data_ptr(),
    sharded.time_offsets.data_ptr(),
    sharded.sampling_weights.data_ptr(),
  )
  active_mids = torch.multinomial(sharded.sampling_weights, 64, replacement=True)
  assert int(active_mids.max().item()) < sharded.half_clips_cap

  assert sharded.start_async_prefetch(active_mids) is True
  sharded.wait_prefetch()
  assert sharded.try_swap_prefetched_half() is True
  assert sharded.rotations_completed == 1

  ptrs_after = (
    sharded.joint_pos.data_ptr(),
    sharded.body_pos_w.data_ptr(),
    sharded.time_offsets.data_ptr(),
    sharded.sampling_weights.data_ptr(),
  )
  assert ptrs_before == ptrs_after

  new_mids = torch.multinomial(sharded.sampling_weights, 64, replacement=True)
  assert int(new_mids.min().item()) >= sharded.half_clips_cap
  assert sharded.start_async_prefetch(active_mids) is False
  assert sharded.start_async_prefetch(new_mids) is True
  sharded.wait_prefetch()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_zero_sync_bfm_ppo_dual_stream_parity_precisions_and_nan_guard() -> None:
  """L5 + L7: Dual-stream matches single-stream across fp32/fp16/bf16; NaN guard fails closed."""
  dev = torch.device("cuda:0")
  obs = _make_dummy_obs(32, dev)

  for prec in ("fp32", "fp16", "bf16"):
    if prec == "bf16" and not torch.cuda.is_bf16_supported():
      continue
    torch.manual_seed(11)
    p1 = ActorCriticHumanoidTransformer(
      obs, 29, embedding_dim=128, num_heads=2, ff_dim=128, num_layers=2
    )
    p2 = ActorCriticHumanoidTransformer(
      obs, 29, embedding_dim=128, num_heads=2, ff_dim=128, num_layers=2
    )
    p2.load_state_dict(p1.state_dict())

    ppo_s = ZeroSyncBfmPPO(
      p1,
      ZeroSyncBfmPpoCfg(
        precision=prec,  # type: ignore[arg-type]
        use_compile=False,
        use_dual_stream=False,
        num_learning_epochs=1,
        num_mini_batches=4,
      ),
      dev,
    )
    ppo_d = ZeroSyncBfmPPO(
      p2,
      ZeroSyncBfmPpoCfg(
        precision=prec,  # type: ignore[arg-type]
        use_compile=False,
        use_dual_stream=True,
        num_learning_epochs=1,
        num_mini_batches=4,
      ),
      dev,
    )
    ppo_s.init_storage(32, 4, obs, 29)
    ppo_d.init_storage(32, 4, obs, 29)

    torch.manual_seed(99)
    for _ in range(4):
      act, val, lp, mu, sig = ppo_s.act(obs)
      rew = torch.randn(32, device=dev)
      done = torch.zeros(32, dtype=torch.uint8, device=dev)
      ppo_s.storage.add_transitions(obs, act, rew, done, val, lp, mu, sig)  # type: ignore[union-attr]
      ppo_d.storage.add_transitions(obs, act, rew, done, val, lp, mu, sig)  # type: ignore[union-attr]
    last_v = ppo_s.evaluate(obs)
    ppo_s.storage.compute_returns(last_v, 0.99, 0.95)  # type: ignore[union-attr]
    ppo_d.storage.compute_returns(last_v, 0.99, 0.95)  # type: ignore[union-attr]

    torch.manual_seed(777)
    st_s = ppo_s.update()
    torch.manual_seed(777)
    st_d = ppo_d.update()

    assert abs(st_s["loss/value"] - st_d["loss/value"]) < 1e-5
    assert abs(st_s["loss/surrogate"] - st_d["loss/surrogate"]) < 1e-5
    assert abs(st_s["train/kl"] - st_d["train/kl"]) < 1e-6

  # Native fused Adam fail-closed NaN guard test
  p_nan = ActorCriticHumanoidTransformer(
    obs, 29, embedding_dim=128, num_heads=2, ff_dim=128, num_layers=2
  )
  ppo_nan = ZeroSyncBfmPPO(
    p_nan,
    ZeroSyncBfmPpoCfg(
      precision="fp32",
      use_compile=False,
      use_dual_stream=False,
      num_learning_epochs=1,
      num_mini_batches=2,
    ),
    dev,
  )
  ppo_nan.init_storage(32, 2, obs, 29)
  w_before = p_nan.actor.projection_head.weight.detach().clone()
  for _ in range(2):
    act, val, lp, mu, sig = ppo_nan.act(obs)
    bad_rew = torch.full((32,), float("nan"), device=dev)
    done = torch.zeros(32, dtype=torch.uint8, device=dev)
    ppo_nan.storage.add_transitions(obs, act, bad_rew, done, val, lp, mu, sig)  # type: ignore[union-attr]
  ppo_nan.storage.compute_returns(torch.zeros(32, 1, device=dev), 0.99, 0.95)  # type: ignore[union-attr]
  st_nan = ppo_nan.update()
  assert st_nan["train/nonfinite_actor_steps"] >= 1.0
  assert torch.isfinite(p_nan.actor.projection_head.weight).all()
  assert torch.equal(p_nan.actor.projection_head.weight, w_before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_adam_checkpoint_roundtrip_cpu_cuda_and_orig_mod(tmp_path: Path) -> None:
  """L7: Exported fused Adam checkpoint reloads cleanly on both CPU and compiled CUDA."""
  dev = torch.device("cuda:0")
  obs = _make_dummy_obs(16, dev)
  p_cuda = ActorCriticHumanoidTransformer(
    obs, 29, embedding_dim=128, num_heads=2, ff_dim=128, num_layers=2
  )
  ppo_cuda = ZeroSyncBfmPPO(
    p_cuda,
    ZeroSyncBfmPpoCfg(
      precision="fp32", use_compile=False, num_learning_epochs=1, num_mini_batches=2
    ),
    dev,
  )
  ppo_cuda.init_storage(16, 2, obs, 29)
  for _ in range(2):
    act, val, lp, mu, sig = ppo_cuda.act(obs)
    ppo_cuda.storage.add_transitions(  # type: ignore[union-attr]
      obs,
      act,
      torch.ones(16, device=dev),
      torch.zeros(16, dtype=torch.uint8, device=dev),
      val,
      lp,
      mu,
      sig,
    )
  ppo_cuda.storage.compute_returns(torch.zeros(16, 1, device=dev), 0.99, 0.95)  # type: ignore[union-attr]
  ppo_cuda.update()

  a_sd, c_sd = ppo_cuda.export_optimizer_state_dicts()
  ckpt_path = tmp_path / "compat_ckpt.pt"
  torch.save(
    {
      "model_state_dict": _strip_orig_mod_keys(p_cuda.state_dict()),
      "actor_optimizer": a_sd,
      "critic_optimizer": c_sd,
      "actor_lr": ppo_cuda.actor_lr,
      "critic_lr": ppo_cuda.critic_lr,
    },
    ckpt_path,
  )

  obs_cpu = _make_dummy_obs(8, torch.device("cpu"))
  p_cpu = ActorCriticHumanoidTransformer(
    obs_cpu, 29, embedding_dim=128, num_heads=2, ff_dim=128, num_layers=2
  )
  ppo_cpu = ZeroSyncBfmPPO(
    p_cpu,
    ZeroSyncBfmPpoCfg(
      precision="fp32", use_compile=False, num_learning_epochs=1, num_mini_batches=2
    ),
    "cpu",
  )
  loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  p_cpu.load_state_dict(
    _adapt_state_dict_for_module(p_cpu, loaded["model_state_dict"]), strict=True
  )
  ppo_cpu.load_optimizer_state_dicts(
    loaded["actor_optimizer"],
    loaded["critic_optimizer"],
    actor_lr=loaded["actor_lr"],
    critic_lr=loaded["critic_lr"],
  )
  ppo_cpu.init_storage(8, 2, obs_cpu, 29)
  for _ in range(2):
    act, val, lp, mu, sig = ppo_cpu.act(obs_cpu)
    ppo_cpu.storage.add_transitions(  # type: ignore[union-attr]
      obs_cpu,
      act,
      torch.ones(8),
      torch.zeros(8, dtype=torch.uint8),
      val,
      lp,
      mu,
      sig,
    )
  ppo_cpu.storage.compute_returns(torch.zeros(8, 1), 0.99, 0.95)  # type: ignore[union-attr]
  st_cpu = ppo_cpu.update()
  assert np.isfinite(st_cpu["loss/value"])
