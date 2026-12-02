#!/usr/bin/env python3
"""Self-contained Colab / Multi-GPU Verification Suite for ScaleBFM Transformer Fast.

Runs completely asset-free (no /data/HUAN required) on:
  - Google Colab T4 (sm_75, 15 GB VRAM, ~64 MB /dev/shm -> tests bf16->fp16 fallback)
  - Google Colab L4 (sm_89, 24 GB VRAM) / A100 (sm_80, 40/80 GB VRAM)
  - NVIDIA RTX PRO 6000 Blackwell (sm_120, 96 GB VRAM, 188 SMs)
  - CPU-only / macOS environments (verifies lazy Triton fallback & math exactness)

Usage (Colab or local):
  python scripts/colab_verify_transformer_fast.py [--model-size m] [--batch-size 1024] [--json-out report.json]
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F

from mjlab.tasks.scalebfm.data.memmap_bank import (
  GpuMotionBankCache,
  MotionMemmapBank,
  _auto_gpu_cache_budget_bytes,
)
from mjlab.tasks.scalebfm.rl.actor_critic_bfm import ActorCriticHumanoidTransformer
from mjlab.tasks.scalebfm.rl.triton_rmsnorm import (
  HAS_TRITON as HAS_TRITON_NORM,
)
from mjlab.tasks.scalebfm.rl.triton_rmsnorm import (
  fused_add_rms_norm,
)
from mjlab.tasks.scalebfm.rl.triton_tiny_attn import (
  HAS_TRITON as HAS_TRITON_ATTN,
)
from mjlab.tasks.scalebfm.rl.triton_tiny_attn import (
  _math_attn_bshd,
  tiny_attn_bshd_fused_kv,
  tiny_attn_bshd_fused_qk,
)
from mjlab.tasks.scalebfm.rl.zero_sync_bfm_ppo import (
  ZeroSyncBfmPPO,
  ZeroSyncBfmPpoCfg,
  resolve_precision_mode,
)
from mjlab.utils import async_io as aio_mod
from mjlab.utils.async_io import AsyncCheckpointWorker, _get_shm_free_bytes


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


def _make_synthetic_bank(
  bank_dir: Path, num_motions: int = 32, clip_len: int = 64
) -> Path:
  bank_dir.mkdir(parents=True, exist_ok=True)
  rng = np.random.default_rng(7)
  tf = num_motions * clip_len
  (rng.standard_normal((tf, 29)).astype(np.float32) * 0.1 + 1.0).tofile(
    bank_dir / "joint_pos.bin"
  )
  (rng.standard_normal((tf, 29)).astype(np.float32) * 0.1 + 20.0).tofile(
    bank_dir / "joint_vel.bin"
  )
  (rng.standard_normal((tf, 14, 3)).astype(np.float32) * 0.1 + 100.0).tofile(
    bank_dir / "body_pos_w.bin"
  )
  bq = rng.standard_normal((tf, 14, 4)).astype(np.float32)
  bq /= np.linalg.norm(bq, axis=-1, keepdims=True) + 1e-8
  bq.tofile(bank_dir / "body_quat_w.bin")
  (rng.standard_normal((tf, 14, 3)).astype(np.float32) * 0.1 + 200.0).tofile(
    bank_dir / "body_lin_vel_w.bin"
  )
  (rng.standard_normal((tf, 14, 3)).astype(np.float32) * 0.1 + 300.0).tofile(
    bank_dir / "body_ang_vel_w.bin"
  )
  meta = {
    "fps": 50.0,
    "num_frames": tf,
    "num_motions": num_motions,
    "num_joints": 29,
    "num_bodies": 14,
    "joint_names": [f"j_{i}" for i in range(29)],
    "body_names": ["pelvis"] + [f"b_{i}" for i in range(1, 14)],
    "clip_names": [f"clip_{i}" for i in range(num_motions)],
    "offsets": [i * clip_len for i in range(num_motions)],
    "lengths": [clip_len for _ in range(num_motions)],
  }
  (bank_dir / "meta.json").write_text(json.dumps(meta))
  return bank_dir


def run_verification(
  *,
  model_size: str = "m",
  batch_size: int = 1024,
  simulate_colab_t4: bool = False,
) -> dict[str, Any]:
  has_cuda = torch.cuda.is_available()
  dev = torch.device("cuda:0" if has_cuda else "cpu")
  hw: dict[str, Any] = {
    "device": str(dev),
    "torch_version": torch.__version__,
    "has_triton_attn": HAS_TRITON_ATTN,
    "has_triton_norm": HAS_TRITON_NORM,
    "shm_free_mb": round((_get_shm_free_bytes() or 0) / (1024**2), 1),
  }
  if has_cuda:
    props = torch.cuda.get_device_properties(dev)
    free_b, total_b = torch.cuda.mem_get_info(dev)
    hw.update(
      {
        "gpu_name": props.name,
        "compute_capability": f"sm_{props.major}{props.minor}",
        "sm_count": props.multi_processor_count,
        "vram_total_gb": round(total_b / (1024**3), 2),
        "vram_free_gb": round(free_b / (1024**3), 2),
        "bf16_supported": bool(props.major >= 8 and torch.cuda.is_bf16_supported()),
      }
    )

  results: dict[str, Any] = {"hardware": hw, "checks": {}, "benchmarks": {}}
  print("=" * 72)
  print("ScaleBFM Transformer Fast — Colab / Multi-GPU Verification Suite")
  print(json.dumps(hw, indent=2))
  print("=" * 72)

  # 1. Precision resolution & sm_75 fallback
  resolved_bf16 = resolve_precision_mode("bf16", dev)
  results["checks"]["precision_bf16_resolved"] = resolved_bf16
  if simulate_colab_t4 and has_cuda:
    orig_cap = torch.cuda.get_device_capability
    try:
      torch.cuda.get_device_capability = lambda _d=None: (7, 5)  # type: ignore[assignment]
      t4_fb = resolve_precision_mode("bf16", dev)
      assert t4_fb == "fp16", f"Expected sm_75 bf16->fp16 fallback, got {t4_fb}"
      results["checks"]["simulated_t4_bf16_fallback"] = t4_fb
    finally:
      torch.cuda.get_device_capability = orig_cap

  # 2. Triton TinyAttn v2 & Persistent Add+RMSNorm numerical parity
  torch.manual_seed(0)
  B, S, T, H, D = 64, 6, 7, 8, 64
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
  assert qk.grad is not None and qk_ref.grad is not None
  assert v.grad is not None and v_ref.grad is not None
  attn_err = {
    "fused_qk_fwd_max_err": float((out - out_ref).abs().max().item()),
    "fused_qk_dqk_max_err": float((qk.grad - qk_ref.grad).abs().max().item()),
    "fused_qk_dv_max_err": float((v.grad - v_ref.grad).abs().max().item()),
  }
  assert attn_err["fused_qk_fwd_max_err"] < 5e-6
  assert attn_err["fused_qk_dqk_max_err"] < 5e-6

  q_ca = torch.randn(B, S, H, D, device=dev, requires_grad=True)
  kv_ca = torch.randn(B, T, 2 * H * D, device=dev, requires_grad=True)
  q_ca_r = q_ca.detach().clone().requires_grad_(True)
  kv_ca_r = kv_ca.detach().clone().requires_grad_(True)
  out_ca = tiny_attn_bshd_fused_kv(q_ca, kv_ca, mask_last=False, use_ieee=True)
  k_ca_r, v_ca_r = kv_ca_r.chunk(2, dim=-1)
  out_ca_r = _math_attn_bshd(
    q_ca_r, k_ca_r.view(B, T, H, D), v_ca_r.view(B, T, H, D), mask_last=False
  )
  g_ca = torch.randn_like(out_ca)
  out_ca.backward(g_ca)
  out_ca_r.backward(g_ca)
  assert kv_ca.grad is not None and kv_ca_r.grad is not None
  attn_err["fused_kv_fwd_max_err"] = float((out_ca - out_ca_r).abs().max().item())
  attn_err["fused_kv_dkv_max_err"] = float(
    (kv_ca.grad - kv_ca_r.grad).abs().max().item()
  )
  assert attn_err["fused_kv_fwd_max_err"] < 5e-6
  results["checks"]["triton_tiny_attn_v2_ieee"] = attn_err

  x = torch.randn(128, 6, 512, device=dev, requires_grad=True)
  r = torch.randn(128, 6, 512, device=dev, requires_grad=True)
  w = torch.randn(512, device=dev, requires_grad=True)
  gy, gnx = torch.randn_like(x), torch.randn_like(x)
  y1, nx1 = fused_add_rms_norm(x, r, w, 1e-8)
  (y1 * gy + nx1 * gnx).sum().backward()
  assert w.grad is not None
  dw1 = w.grad.clone()
  x.grad = r.grad = w.grad = None
  y2, nx2 = fused_add_rms_norm(x, r, w, 1e-8)
  (y2 * gy + nx2 * gnx).sum().backward()
  assert w.grad is not None
  assert torch.equal(y1, y2) and torch.equal(dw1, w.grad)
  xr = x.detach().clone().requires_grad_(True)
  rr = r.detach().clone().requires_grad_(True)
  wr = w.detach().clone().requires_grad_(True)
  y_ref = F.rms_norm(xr + rr, (512,), wr, 1e-8)
  (y_ref * gy + (xr + rr) * gnx).sum().backward()
  assert wr.grad is not None
  results["checks"]["add_rmsnorm_fp32"] = {
    "fwd_max_err": float((y1 - y_ref).abs().max().item()),
    "dw_max_err": float((dw1 - wr.grad).abs().max().item()),
    "bitwise_deterministic": True,
  }
  assert results["checks"]["add_rmsnorm_fp32"]["fwd_max_err"] < 5e-6

  # 3. DMA race + GpuMotionBankCache 2-bank rotation + /dev/shm guard
  with tempfile.TemporaryDirectory() as td:
    td_p = Path(td)
    bank_dir = _make_synthetic_bank(td_p / "bank")
    bank = MotionMemmapBank(bank_dir)
    if has_cuda:
      gidx = torch.randint(0, bank.num_frames, (512,), dtype=torch.long)
      a = bank.gather(bank.body_pos_w, gidx, dev)
      b = bank.gather(bank.body_lin_vel_w, gidx, dev)
      c = bank.gather(bank.body_ang_vel_w, gidx, dev)
      torch.cuda.synchronize(dev)
      assert torch.equal(a.cpu(), bank.body_pos_w.index_select(0, gidx))
      assert torch.equal(b.cpu(), bank.body_lin_vel_w.index_select(0, gidx))
      assert torch.equal(c.cpu(), bank.body_ang_vel_w.index_select(0, gidx))

      budget_97g = _auto_gpu_cache_budget_bytes(dev, 97 * 1024**3)
      sharded = GpuMotionBankCache(
        bank, dev, max_vram_bytes=int(bank.total_bytes * 0.40), chunk_clips=4
      )
      assert sharded.body_pos_w is not None
      ptr0 = sharded.body_pos_w.data_ptr()
      mids = torch.multinomial(sharded.sampling_weights, 32, replacement=True)
      assert sharded.start_async_prefetch(mids)
      sharded.wait_prefetch()
      assert sharded.try_swap_prefetched_half()
      assert sharded.body_pos_w is not None
      assert sharded.body_pos_w.data_ptr() == ptr0
      results["checks"]["gpu_motion_bank_cache"] = {
        "auto_budget_for_97gib_bank_gb": round(budget_97g / (1024**3), 2),
        "invariant_data_ptr_across_rotation": True,
        "dma_race_free": True,
      }

    orig_shm_fn = aio_mod._get_shm_free_bytes
    try:
      aio_mod._get_shm_free_bytes = lambda _p="/dev/shm": 4096
      worker = AsyncCheckpointWorker(initial_shm_bytes=1024 * 1024)
      try:
        ckpt_file = td_p / "shm_test.pt"
        worker.submit_save({"iter": 1, "w": torch.randn(256, 256)}, ckpt_file)
        worker.flush()
        assert worker.total_sync_fallback_saves == 1 and ckpt_file.exists()
      finally:
        worker.close()
    finally:
      aio_mod._get_shm_free_bytes = orig_shm_fn
    results["checks"]["shm_guard_fallback"] = True

  # 4. ZeroSyncBfmPPO precision + dual-stream micro-benchmark
  presets: dict[str, dict[str, Any]] = {
    "s": dict(embedding_dim=128, num_heads=2, ff_dim=128, num_layers=2),
    "m": dict(embedding_dim=256, num_heads=4, ff_dim=256, num_layers=4),
    "xl": dict(embedding_dim=384, num_heads=6, ff_dim=384, num_layers=6),
    "xxxl_6l": dict(
      embedding_dim=768,
      num_heads=12,
      ff_dim=1536,
      num_layers=6,
      critic_embedding_dim=512,
      critic_num_heads=8,
      critic_ff_dim=512,
      critic_num_layers=6,
    ),
  }
  arch = presets[model_size]
  obs = _make_dummy_obs(batch_size, dev)
  precs = ["fp32"] if not has_cuda else ["fp32", "tf32", "fp16"]
  if has_cuda and hw.get("bf16_supported"):
    precs.append("bf16")

  for prec in precs:
    for dual in [False, True] if has_cuda else [False]:
      policy = ActorCriticHumanoidTransformer(obs, 29, **arch)
      ppo = ZeroSyncBfmPPO(
        policy,
        ZeroSyncBfmPpoCfg(
          precision=cast(Any, prec),
          use_compile=False,
          use_dual_stream=dual,
          num_learning_epochs=1,
          num_mini_batches=4,
        ),
        dev,
      )
      ppo.init_storage(batch_size, 4, obs, 29)
      assert ppo.storage is not None
      for _ in range(4):
        act, val, lp, mu, sig = ppo.act(obs)
        ppo.storage.add_transitions(
          obs,
          act,
          torch.randn(batch_size, device=dev),
          torch.zeros(batch_size, dtype=torch.uint8, device=dev),
          val,
          lp,
          mu,
          sig,
        )
      ppo.storage.compute_returns(ppo.evaluate(obs), 0.99, 0.95)
      _ = ppo.update()
      for _ in range(4):
        act, val, lp, mu, sig = ppo.act(obs)
        ppo.storage.add_transitions(
          obs,
          act,
          torch.randn(batch_size, device=dev),
          torch.zeros(batch_size, dtype=torch.uint8, device=dev),
          val,
          lp,
          mu,
          sig,
        )
      ppo.storage.compute_returns(ppo.evaluate(obs), 0.99, 0.95)
      if has_cuda:
        torch.cuda.synchronize(dev)
      t0 = time.perf_counter()
      st = ppo.update()
      if has_cuda:
        torch.cuda.synchronize(dev)
      dt_ms = (time.perf_counter() - t0) * 1000.0
      assert np.isfinite(st["loss/value"]) and np.isfinite(st["loss/surrogate"])
      tag = f"{prec}_{'dual' if dual else 'single'}"
      results["benchmarks"][tag] = {
        "update_ms": round(dt_ms, 2),
        "samples_per_sec": round((batch_size * 4) / (dt_ms / 1000.0), 1),
        "kl": round(st["train/kl"], 6),
      }
      print(
        f"  [{tag:12s}] update={dt_ms:7.2f} ms | "
        f"{results['benchmarks'][tag]['samples_per_sec']:10.1f} samples/s | "
        f"v_loss={st['loss/value']:.4f}"
      )

  print("=" * 72)
  print("ALL COLAB / MULTI-GPU VERIFICATION CHECKS PASSED!")
  return results


def main() -> None:
  ap = argparse.ArgumentParser(
    description="Verify ScaleBFM Transformer Fast on Colab / Local GPU / CPU"
  )
  ap.add_argument("--model-size", choices=["s", "m", "xl", "xxxl_6l"], default="m")
  ap.add_argument("--batch-size", type=int, default=1024)
  ap.add_argument("--simulate-colab-t4", action="store_true")
  ap.add_argument("--json-out", type=Path, default=None)
  args = ap.parse_args()
  res = run_verification(
    model_size=args.model_size,
    batch_size=args.batch_size,
    simulate_colab_t4=args.simulate_colab_t4,
  )
  if args.json_out is not None:
    args.json_out.write_text(json.dumps(res, indent=2))
    print(f"Wrote JSON report -> {args.json_out}")


if __name__ == "__main__":
  main()
