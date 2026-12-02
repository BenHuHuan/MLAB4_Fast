"""Unit & parity tests for ScaleBFM Wave 1 GPU optimizations (A1, A3a-d, C1-Strict DDP)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
import torch.distributed as _torch_dist
import torch.nn.functional as F
from torch.distributions import Normal
from torch.multiprocessing.spawn import spawn

from mjlab.tasks.scalebfm.rl.actor_critic_bfm import ActorCriticHumanoidTransformer
from mjlab.tasks.scalebfm.rl.humanoid_transformer import (
  HumanoidTransformer,
  RoPEPositionalEncoding,
  TaskEmbedder,
)
from mjlab.tasks.scalebfm.rl.runner import (
  _adapt_state_dict_for_module,
  _strip_orig_mod_keys,
)
from mjlab.tasks.scalebfm.rl.triton_rmsnorm import (
  fused_add_rms_norm,
  fused_add_rmsnorm_rope,
)
from mjlab.tasks.scalebfm.rl.triton_tiny_attn import (
  _math_attn_bshd,
  tiny_attn_bshd,
  tiny_attn_bshd_fused_kv,
  tiny_attn_bshd_fused_qk,
)
from mjlab.tasks.scalebfm.rl.zero_sync_bfm_ppo import (
  ZeroSyncBfmPPO,
  ZeroSyncBfmPpoCfg,
  _precision_context,
  analytical_ppo_actor_loss,
  resolve_compile_mode,
)

dist: Any = _torch_dist


def _make_obs(B: int, device: torch.device) -> dict[str, torch.Tensor]:
  torch.manual_seed(123)
  return {
    "policy": torch.randn(B, 3, 64, device=device),
    "policy_task": torch.randn(B, 6, 253, device=device),
    "critic": torch.randn(B, 3, 266, device=device),
    "critic_task": torch.randn(B, 7, 337, device=device),
    "action": torch.randn(B, 3, 29, device=device),
    "mode": torch.randint(0, 2, (B, 14), device=device).float(),
    "mode_mapping": torch.randint(0, 2, (B, 253), device=device).float(),
  }


def test_a3a_fused_add_rmsnorm_rope_cpu_fallback_exact() -> None:
  """A3a: CPU fallback of fused_add_rmsnorm_rope matches exact PyTorch fwd & bwd."""
  dev = torch.device("cpu")
  torch.manual_seed(7)
  B, S, D = 8, 6, 64
  rope = RoPEPositionalEncoding(D)
  x = torch.randn(B, S, D, device=dev, requires_grad=True)
  r = torch.randn(B, S, D, device=dev, requires_grad=True)
  w = torch.randn(D, device=dev, requires_grad=True)
  x_ref = x.detach().clone().requires_grad_(True)
  r_ref = r.detach().clone().requires_grad_(True)
  w_ref = w.detach().clone().requires_grad_(True)

  nx_ref = x_ref + r_ref
  xn_ref = F.rms_norm(nx_ref, (D,), w_ref, 1e-8)
  xr_ref = rope(xn_ref)
  xn, xr, nx = fused_add_rmsnorm_rope(x, r, w, rope.cos_cached, rope.sin_cached, 1e-8)

  dn, dr, dnx = torch.randn_like(xn), torch.randn_like(xr), torch.randn_like(nx)
  (xn_ref * dn + xr_ref * dr + nx_ref * dnx).sum().backward()
  (xn * dn + xr * dr + nx * dnx).sum().backward()

  assert (xn - xn_ref).abs().max().item() < 1e-6
  assert (xr - xr_ref).abs().max().item() < 1e-6
  assert (nx - nx_ref).abs().max().item() == 0.0
  assert x.grad is not None and x_ref.grad is not None
  assert r.grad is not None and r_ref.grad is not None
  assert w.grad is not None and w_ref.grad is not None
  assert (x.grad - x_ref.grad).abs().max().item() < 1e-5
  assert (r.grad - r_ref.grad).abs().max().item() < 1e-5
  assert (w.grad - w_ref.grad).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a3a_fused_add_rmsnorm_rope_cuda_parity_and_fp32_residual_fallback() -> None:
  """A3a: CUDA Triton fused_add_rmsnorm_rope exact FP32, BF16, fp32_residual_fallback & full model."""
  dev = torch.device("cuda:0")
  torch.manual_seed(11)
  B, S, D = 64, 6, 256
  rope = RoPEPositionalEncoding(D).to(dev)

  # 1. Strict FP32 parity (<1e-5)
  x = torch.randn(B, S, D, device=dev, requires_grad=True)
  r = torch.randn(B, S, D, device=dev, requires_grad=True)
  w = torch.randn(D, device=dev, requires_grad=True)
  x_ref = x.detach().clone().requires_grad_(True)
  r_ref = r.detach().clone().requires_grad_(True)
  w_ref = w.detach().clone().requires_grad_(True)

  nx_ref = x_ref + r_ref
  xn_ref = F.rms_norm(nx_ref, (D,), w_ref, 1e-8)
  xr_ref = rope(xn_ref)
  xn, xr, nx = fused_add_rmsnorm_rope(x, r, w, rope.cos_cached, rope.sin_cached, 1e-8)

  dn, dr, dnx = torch.randn_like(xn), torch.randn_like(xr), torch.randn_like(nx)
  (xn_ref * dn + xr_ref * dr + nx_ref * dnx).sum().backward()
  (xn * dn + xr * dr + nx * dnx).sum().backward()

  assert (xn - xn_ref).abs().max().item() < 1e-5
  assert (xr - xr_ref).abs().max().item() < 1e-5
  assert (nx - nx_ref).abs().max().item() == 0.0
  assert x.grad is not None and x_ref.grad is not None
  assert r.grad is not None and r_ref.grad is not None
  assert w.grad is not None and w_ref.grad is not None
  assert (x.grad - x_ref.grad).abs().max().item() < 1e-5
  assert (r.grad - r_ref.grad).abs().max().item() < 1e-5
  assert (w.grad - w_ref.grad).abs().max().item() < 1e-4

  # 2. fp32_residual_fallback: FP32 new_x + direct BF16 out_norm / out_rope
  major, _ = torch.cuda.get_device_capability(dev)
  if major >= 8 and torch.cuda.is_bf16_supported():
    xf = torch.randn(B, S, D, device=dev, dtype=torch.float32, requires_grad=True)
    rb = torch.randn(B, S, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    wf = torch.randn(D, device=dev, dtype=torch.float32, requires_grad=True)
    xn_b, xr_b, nx_f = fused_add_rmsnorm_rope(
      xf, rb, wf, rope.cos_cached, rope.sin_cached, 1e-8, out_dtype_bf16=True
    )
    assert nx_f.dtype == torch.float32
    assert xn_b.dtype == torch.bfloat16
    assert xr_b.dtype == torch.bfloat16
    (xn_b.float().sum() + xr_b.float().sum() + nx_f.sum()).backward()
    assert xf.grad is not None and xf.grad.dtype == torch.float32
    assert rb.grad is not None and rb.grad.dtype == torch.bfloat16
    assert wf.grad is not None and torch.isfinite(wf.grad).all()

    out_b, new_x_f = fused_add_rms_norm(
      xf.detach(), rb.detach(), wf.detach(), out_dtype_bf16=True
    )
    assert out_b.dtype == torch.bfloat16 and new_x_f.dtype == torch.float32

  # 3. Full HumanoidTransformer fused vs unfused strict IEEE FP32 parity + compile fullgraph=True
  m_fused = HumanoidTransformer(
    64,
    29,
    29,
    embed_dim=128,
    num_heads=2,
    ff_dim=128,
    num_layers=3,
    use_fused_add_rmsnorm=True,
  ).to(dev)
  m_unfused = HumanoidTransformer(
    64,
    29,
    29,
    embed_dim=128,
    num_heads=2,
    ff_dim=128,
    num_layers=3,
    use_fused_add_rmsnorm=False,
  ).to(dev)
  m_unfused.load_state_dict(m_fused.state_dict(), strict=True)
  prop = torch.randn(16, 3, 64, device=dev)
  act = torch.randn(16, 3, 29, device=dev)
  tok = torch.randn(16, 6, 128, device=dev)
  with _precision_context("fp32", dev):
    y_f = m_fused(prop, act, tok)
    y_u = m_unfused(prop, act, tok)
    y_f.pow(2).mean().backward()
    y_u.pow(2).mean().backward()
  assert (y_f - y_u).abs().max().item() < 1e-4
  for (n1, p1), (_n2, p2) in zip(
    m_fused.named_parameters(), m_unfused.named_parameters(), strict=True
  ):
    assert p1.grad is not None and p2.grad is not None
    assert (p1.grad - p2.grad).abs().max().item() < 1e-3, f"Grad mismatch on {n1}"

  # Verify fp32_residual_fallback=True keeps block residual FP32 under BF16 with compile(fullgraph=True)
  if major >= 8 and torch.cuda.is_bf16_supported():
    m_fb = HumanoidTransformer(
      64,
      29,
      29,
      embed_dim=128,
      num_heads=2,
      ff_dim=128,
      num_layers=3,
      use_fused_add_rmsnorm=True,
      fp32_residual_fallback=True,
    ).to(dev)
    dtypes: list[torch.dtype] = []
    h = m_fb.transformer_blocks[1].register_forward_hook(
      lambda _m, inp, _o: dtypes.append(inp[0].dtype)
    )
    with _precision_context("bf16", dev):
      y_fb = m_fb(prop, act, tok.to(torch.bfloat16))
    h.remove()
    assert dtypes[0] == torch.float32
    assert torch.isfinite(y_fb).all()
    c_fb = torch.compile(m_fb, fullgraph=True)
    with _precision_context("bf16", dev):
      y_cfb = c_fb(prop, act, tok.to(torch.bfloat16))
    assert torch.isfinite(y_cfb).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a3b_tiny_attn_v3_no_out_saved_and_strict_parity() -> None:
  """A3b: Verify Out is NOT saved in autograd ctx + strict FP32 (<1e-5) & BF16 parity."""
  dev = torch.device("cuda:0")
  torch.manual_seed(19)
  B, S, H, HD = 32, 6, 4, 64
  D = H * HD

  # 1. Verify Out is NOT saved for backward across all 3 custom ops
  for mode in ("std", "qk", "kv"):
    saved_ptrs: list[int] = []

    def _pack(t: torch.Tensor, ptrs: list[int] = saved_ptrs) -> torch.Tensor:
      ptrs.append(t.data_ptr())
      return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda x: x):
      if mode == "std":
        q = torch.randn(B, 1, H, HD, device=dev, requires_grad=True)
        k = torch.randn(B, S, H, HD, device=dev, requires_grad=True)
        v = torch.randn(B, S, H, HD, device=dev, requires_grad=True)
        out = tiny_attn_bshd(q, k, v, mask_last=False, use_ieee=True)
      elif mode == "qk":
        qk = torch.randn(B, S, 2 * D, device=dev, requires_grad=True)
        v = torch.randn(B, S, H, HD, device=dev, requires_grad=True)
        out = tiny_attn_bshd_fused_qk(qk, v, mask_last=True, use_ieee=True)
      else:
        q = torch.randn(B, S, H, HD, device=dev, requires_grad=True)
        kv = torch.randn(B, 7, 2 * D, device=dev, requires_grad=True)
        out = tiny_attn_bshd_fused_kv(q, kv, mask_last=False, use_ieee=True)
    assert out.data_ptr() not in saved_ptrs, f"Out tensor was still saved in {mode}!"

  # 2. Strict FP32 (<1e-5) and BF16 parity
  for dt, use_ieee, tol in [(torch.float32, True, 1e-5), (torch.bfloat16, False, 5e-2)]:
    qk = torch.randn(B, S, 2 * D, device=dev, dtype=dt, requires_grad=True)
    v = torch.randn(B, S, H, HD, device=dev, dtype=dt, requires_grad=True)
    qk_r = qk.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    out = tiny_attn_bshd_fused_qk(qk, v, mask_last=True, use_ieee=use_ieee)
    out_r = _math_attn_bshd(
      qk_r[..., :D].view(B, S, H, HD),
      qk_r[..., D:].view(B, S, H, HD),
      v_r,
      mask_last=True,
    )
    do = torch.randn_like(out)
    (out * do).sum().backward()
    (out_r * do).sum().backward()
    assert (out - out_r).abs().max().item() < tol
    assert qk.grad is not None and qk_r.grad is not None
    assert v.grad is not None and v_r.grad is not None
    assert (qk.grad - qk_r.grad).abs().max().item() < tol
    assert (v.grad - v_r.grad).abs().max().item() < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_a3c_packed_bf16_storage_split_embedder_and_model_500_hot_reload() -> None:
  """A3c: Packed BF16 storage (gated on bf16), scalar sigma, zero-cat TaskEmbedder & model_500.pt."""
  dev = torch.device("cuda:0")
  obs = _make_obs(32, dev)

  # 1. Zero-cat TaskEmbedder(t, m) matches TaskEmbedder(cat(t, m)) strictly
  emb = TaskEmbedder(253 + 14, 128).to(dev)
  t = obs["policy_task"] * obs["mode_mapping"].unsqueeze(-2)
  m = obs["mode"]
  y_split = emb(t, m)
  y_cat = emb(torch.cat([t, m.unsqueeze(-2).expand(-1, 6, -1)], dim=-1))
  assert (y_split - y_cat).abs().max().item() < 1e-5

  # 2. BF16 storage gating: BF16 only in precision="bf16", FP32 in precision="fp32"/"fp16"
  major, _ = torch.cuda.get_device_capability(dev)
  pol = ActorCriticHumanoidTransformer(
    obs, 29, embedding_dim=128, num_heads=2, ff_dim=128, num_layers=2
  )
  ppo_fp32 = ZeroSyncBfmPPO(
    pol, ZeroSyncBfmPpoCfg(precision="fp32", use_compile=False), dev
  )
  ppo_fp32.init_storage(32, 2, obs, 29)
  assert ppo_fp32.storage is not None
  assert ppo_fp32.storage.obs["policy"].dtype == torch.float32
  assert "mode_mapping" not in ppo_fp32.storage.obs
  assert ppo_fp32.storage.sigma.shape == (1, 29)

  if major >= 8 and torch.cuda.is_bf16_supported():
    pol_b = ActorCriticHumanoidTransformer(
      obs, 29, embedding_dim=128, num_heads=2, ff_dim=128, num_layers=2
    )
    ppo_bf16 = ZeroSyncBfmPPO(
      pol_b,
      ZeroSyncBfmPpoCfg(
        precision="bf16", use_compile=False, num_learning_epochs=1, num_mini_batches=2
      ),
      dev,
    )
    ppo_bf16.init_storage(32, 2, obs, 29)
    assert ppo_bf16.storage is not None
    assert ppo_bf16.storage.obs["policy"].dtype == torch.bfloat16
    assert ppo_bf16.storage.obs["critic_task"].dtype == torch.bfloat16
    assert ppo_bf16.storage.actions.dtype == torch.float32
    assert ppo_bf16.storage.sigma.shape == (1, 29)
    for _ in range(2):
      act, val, lp, mu, sig = ppo_bf16.act(obs)
      ppo_bf16.storage.add_transitions(
        obs,
        act,
        torch.ones(32, device=dev),
        torch.zeros(32, dtype=torch.uint8, device=dev),
        val,
        lp,
        mu,
        sig,
      )
    ppo_bf16.storage.compute_returns(ppo_bf16.evaluate(obs), 0.99, 0.95)
    st = ppo_bf16.update()
    assert st["train/nonfinite_actor_steps"] == 0.0
    assert st["train/nonfinite_critic_steps"] == 0.0

  # 3. Strict 237-key model_500.pt hot-reload compatibility (if checkpoint present on host)
  ckpt_path = Path(
    "/data/HUAN/scalebfm_tiangong3/logs/tiangong3_bfm_xxxl6l_v1/model_500.pt"
  )
  if ckpt_path.exists():
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    pol_xl = ActorCriticHumanoidTransformer(
      obs,
      29,
      embedding_dim=768,
      num_heads=12,
      ff_dim=1536,
      num_layers=6,
      critic_embedding_dim=512,
      critic_num_heads=8,
      critic_ff_dim=512,
      critic_num_layers=6,
    ).to(dev)
    adapted = _adapt_state_dict_for_module(pol_xl, ckpt["model_state_dict"])
    assert len(adapted) == 237
    pol_xl.load_state_dict(adapted, strict=True)
    with torch.no_grad(), _precision_context("bf16", dev):
      out_a = pol_xl.act_inference(obs)
      out_v = pol_xl.evaluate(obs)
    assert torch.isfinite(out_a).all() and torch.isfinite(out_v).all()


def test_a3d_analytical_ppo_actor_loss_exact_fp32_parity() -> None:
  """A3d: Pure-FP32 analytical Normal log_prob/entropy/KL/surrogate matches Normal (<1e-6)."""
  torch.manual_seed(5)
  B, A = 1024, 29
  mean = torch.randn(B, A, requires_grad=True)
  std = torch.empty(B, A).uniform_(0.05, 0.95).requires_grad_(True)
  mean_r = mean.detach().clone().requires_grad_(True)
  std_r = std.detach().clone().requires_grad_(True)

  actions = torch.randn(B, A)
  adv = torch.randn(B, 1)
  old_logp = torch.randn(B, 1)
  old_mu = torch.randn(B, A)
  old_sigma = torch.empty(1, A).uniform_(0.05, 0.95)  # scalar broadcast shape!

  # Reference via torch.distributions.Normal
  dist_r = Normal(mean_r, std_r)
  logp_r = dist_r.log_prob(actions).sum(dim=-1)
  ent_r = dist_r.entropy().sum(dim=-1).mean()
  with torch.no_grad():
    kl_r = torch.sum(
      torch.log(std_r / (old_sigma + 1e-8) + 1e-8)
      + (old_sigma.square() + (old_mu - mean_r).square())
      / (2.0 * std_r.square() + 1e-8)
      - 0.5,
      dim=-1,
    ).mean()
  ratio_r = torch.exp(logp_r - old_logp.squeeze(-1))
  adv_1d = adv.squeeze(-1)
  surr_r = torch.max(-adv_1d * ratio_r, -adv_1d * torch.clamp(ratio_r, 0.8, 1.2)).mean()
  loss_r = surr_r - 0.005 * ent_r
  loss_r.backward()

  loss, surr, ent, kl = analytical_ppo_actor_loss(
    mean, std, actions, adv, old_logp, old_mu, old_sigma, 0.2, 0.005
  )
  loss.backward()

  assert abs(loss.item() - loss_r.item()) < 1e-6
  assert abs(surr.item() - surr_r.item()) < 1e-6
  assert abs(ent.item() - ent_r.item()) < 1e-5
  assert abs(kl.item() - kl_r.item()) < 1e-5
  assert mean.grad is not None and mean_r.grad is not None
  assert std.grad is not None and std_r.grad is not None
  assert (mean.grad - mean_r.grad).abs().max().item() < 1e-6
  assert (std.grad - std_r.grad).abs().max().item() < 1e-5


def test_a1_compile_mode_resolution_and_defaults() -> None:
  """A1: Verify max-autotune-no-cudagraphs on sm_80+, default on sm_75 T4 & CPU, dual_stream=False."""
  cfg = ZeroSyncBfmPpoCfg()
  assert cfg.use_dual_stream is False
  assert resolve_compile_mode("auto", torch.device("cpu")) == "default"
  with (
    mock.patch("torch.cuda.is_available", return_value=True),
    mock.patch("torch.cuda.get_device_capability", return_value=(7, 5)),
  ):
    assert resolve_compile_mode("auto", torch.device("cuda:0")) == "default"
  with (
    mock.patch("torch.cuda.is_available", return_value=True),
    mock.patch("torch.cuda.get_device_capability", return_value=(12, 0)),
  ):
    assert (
      resolve_compile_mode("auto", torch.device("cuda:0"))
      == "max-autotune-no-cudagraphs"
    )


def _ddp_bucket_worker(rank: int, world_size: int, store_path: str) -> None:
  torch.set_num_threads(1)
  if Path("/sys/class/net/lo").exists():
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
  dist.init_process_group(
    "gloo", init_method=f"file://{store_path}", rank=rank, world_size=world_size
  )
  try:
    torch.manual_seed(500 + rank)
    obs = _make_obs(8, torch.device("cpu"))
    pol = ActorCriticHumanoidTransformer(
      obs, 29, embedding_dim=64, num_heads=2, ff_dim=64, num_layers=1
    )
    ppo = ZeroSyncBfmPPO(
      pol,
      ZeroSyncBfmPpoCfg(
        precision="fp32",
        use_compile=False,
        num_learning_epochs=1,
        num_mini_batches=2,
      ),
      "cpu",
    )
    assert ppo._actor_ddp is not None and ppo._critic_ddp is not None
    ppo.init_storage(8, 2, obs, 29)
    for _ in range(2):
      act, val, lp, mu, sig = ppo.act(obs)
      ppo.storage.add_transitions(  # type: ignore[union-attr]
        obs,
        act,
        torch.randn(8) + float(rank) * 2.0,
        torch.zeros(8, dtype=torch.uint8),
        val,
        lp,
        mu,
        sig,
      )
    ppo.storage.compute_returns(ppo.evaluate(obs), 0.99, 0.95)  # type: ignore[union-attr]
    # Verify global cross-rank advantage normalization has zero global mean!
    local_sum = ppo.storage.advantages.sum().double()  # type: ignore[union-attr]
    dist.all_reduce(local_sum, op=dist.ReduceOp.SUM)
    assert abs(local_sum.item()) < 1e-4

    stats = ppo.update()
    # Verify policy state_dict stays clean and identical across ranks
    sd = _strip_orig_mod_keys(pol.state_dict())
    assert all(".module." not in k and not k.startswith("module.") for k in sd)
    w_sum = sum(v.double().sum().item() for v in sd.values())
    vec = torch.tensor(
      [w_sum, stats["loss/value"], stats["train/actor_lr"]], dtype=torch.float64
    )
    gathered = [torch.zeros_like(vec) for _ in range(world_size)]
    dist.all_gather(gathered, vec)
    assert (gathered[0] - gathered[1]).abs().max().item() < 1e-6
  finally:
    dist.destroy_process_group()


def test_c1_bucketed_ddp_grad_adv_and_state_dict_unwrap(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """C1-Strict: 2-rank bucketed DDP grad/weight/global-adv/LR parity + wrapper key unwrapping."""
  # Verify .module. and ._orig_mod. key unwrapping
  obs = _make_obs(4, torch.device("cpu"))
  pol = ActorCriticHumanoidTransformer(
    obs, 29, embedding_dim=64, num_heads=2, ff_dim=64, num_layers=1
  )
  raw_sd = pol.state_dict()
  wrapped_sd = {
    f"module.{k.replace('.', '._orig_mod.', 1)}": v for k, v in raw_sd.items()
  }
  clean = _strip_orig_mod_keys(wrapped_sd)
  assert set(clean.keys()) == set(raw_sd.keys())
  adapted = _adapt_state_dict_for_module(pol, wrapped_sd)
  pol.load_state_dict(adapted, strict=True)

  if not (dist.is_available() and dist.is_gloo_available()):
    pytest.skip("torch.distributed Gloo backend unavailable")
  # Prevent spawned CPU workers from inheriting MUJOCO_GL=egl (set by
  # mjlab/__init__.py after conftest imported mujoco), which crashes on
  # headless Ubuntu CI runners without an EGL driver.
  monkeypatch.setenv("MUJOCO_GL", "disable")
  store_path = str(tmp_path / "ddp_bucket_store")
  spawn(_ddp_bucket_worker, args=(2, store_path), nprocs=2, join=True)
