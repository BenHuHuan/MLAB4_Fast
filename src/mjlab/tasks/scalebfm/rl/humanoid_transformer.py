"""ScaleBFM HumanoidTransformer with Triton TinyAttn v3 (A3b) + Fused Add+RMSNorm+RoPE (A3a).

All parameter names and buffer semantics are 100% preserved for strict hot-reload
compatibility with existing checkpoints (e.g., XXXL-6L 237-tensor ``model_500.pt``).
"""

from __future__ import annotations

import math
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_rmsnorm import fused_add_rms_norm, fused_add_rmsnorm_rope
from .triton_tiny_attn import (
  can_use_triton_tiny_attn,
  tiny_attn_bshd,
  tiny_attn_bshd_fused_kv,
  tiny_attn_bshd_fused_qk,
)


class RoPEPositionalEncoding(nn.Module):
  """Cached zero-allocation RoPE (100% mathematically identical to interleaved ScaleBFM RoPE)."""

  inv_freq: torch.Tensor
  cos_cached: torch.Tensor
  sin_cached: torch.Tensor

  def __init__(self, dim: int, max_seq_len: int = 128, base: float = 10000.0):
    super().__init__()
    self.dim = dim
    self.max_seq_len = max_seq_len
    self.base = base
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    self.register_buffer("inv_freq", inv_freq, persistent=False)
    self._build_cache(max_seq_len, inv_freq.device)

  def _build_cache(self, seq_len: int, device: torch.device) -> None:
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, self.inv_freq.to(device))
    self.register_buffer("cos_cached", torch.cos(freqs).unsqueeze(0), persistent=False)
    self.register_buffer("sin_cached", torch.sin(freqs).unsqueeze(0), persistent=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    seq_len = x.shape[1]
    if seq_len > self.cos_cached.shape[1]:
      self._build_cache(seq_len, x.device)
    cos = self.cos_cached[:, :seq_len, :].to(dtype=x.dtype)
    sin = self.sin_cached[:, :seq_len, :].to(dtype=x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
  """Fused PyTorch 2.x F.rms_norm with FP16/BF16-safe weight cast."""

  def __init__(self, dim: int, eps: float = 1e-8):
    super().__init__()
    self.scale = nn.Parameter(torch.ones(dim))
    self.eps = eps

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), self.scale.to(x.dtype), self.eps)


class SwiGLU(nn.Module):
  """Fused gate+up single-GEMM SwiGLU: output(SiLU(xW) * (xV))."""

  def __init__(self, input_dim: int, hidden_dim: int):
    super().__init__()
    self.input_dim = input_dim
    self.hidden_dim = hidden_dim
    self.gate_up = nn.Linear(input_dim, 2 * hidden_dim, bias=False)
    self.output = nn.Linear(hidden_dim, input_dim, bias=False)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Under CUDA FP16 autocast (max 65,504), quadratic silu(w_x)*v_x (~20k) followed by
    # output projection (~115k in trained Critic) overflows FP16 -> Inf -> RMSNorm NaN.
    # Compute the quadratic gate product & output projection in FP32 under FP16 autocast
    # (returning FP32 directly into the FP32 residual stream); BF16 (max 3.39e38), TF32,
    # and FP32 take the native fast path with zero overhead.
    if (
      x.is_cuda
      and torch.is_autocast_enabled("cuda")
      and torch.get_autocast_dtype("cuda") == torch.float16
    ):
      w_x, v_x = self.gate_up(x).chunk(2, dim=-1)
      with torch.autocast("cuda", enabled=False):
        return self.output(F.silu(w_x.float()) * v_x.float())
    w_x, v_x = self.gate_up(x).chunk(2, dim=-1)
    return self.output(F.silu(w_x) * v_x)


def _attn_bshd_fallback(
  q: torch.Tensor,
  k: torch.Tensor,
  v: torch.Tensor,
  *,
  mask_last: bool,
  scale: float,
  bias_mask: torch.Tensor | None = None,
) -> torch.Tensor:
  """Exact PyTorch math fallback when Triton TinyAttn is unavailable or ineligible."""
  qt = q.transpose(1, 2)
  kt = k.transpose(1, 2)
  vt = v.transpose(1, 2)
  scores = torch.matmul(qt, kt.transpose(-2, -1)).float() * scale
  if mask_last:
    if bias_mask is not None:
      scores = scores + bias_mask.float()
    elif q.shape[1] > 1:
      sq, sk = q.shape[1], k.shape[1]
      m = torch.zeros((1, 1, sq, sk), dtype=torch.bool, device=q.device)
      m[:, :, :-1, -1] = True
      scores = scores.masked_fill(m, -1.0e9)
  probs = F.softmax(scores, dim=-1).to(v.dtype)
  return torch.matmul(probs, vt).transpose(1, 2)


class HumanoidTransformerBlock(nn.Module):
  """Blackwell MLAB4_Fast Transformer Block: Triton TinyAttn v3 + Fused Add+RMSNorm+RoPE."""

  def __init__(
    self,
    embed_dim: int,
    num_heads: int,
    ff_dim: int,
    *,
    use_fused_add_rmsnorm: bool = True,
    fp32_residual_fallback: bool = False,
  ):
    super().__init__()
    assert embed_dim % num_heads == 0, (
      f"embed_dim={embed_dim} not divisible by num_heads={num_heads}"
    )
    self.embed_dim = embed_dim
    self.num_heads = num_heads
    self.head_dim = embed_dim // num_heads
    self.scale = 1.0 / math.sqrt(self.head_dim)
    self.use_fused_add_rmsnorm = bool(use_fused_add_rmsnorm)
    self.fp32_residual_fallback = bool(fp32_residual_fallback)

    # Exact parameter names preserved for 100% hot-reload compatibility with existing checkpoints!
    self.sa_qk = nn.Linear(embed_dim, 2 * embed_dim)
    self.sa_v = nn.Linear(embed_dim, embed_dim)
    self.sa_out = nn.Linear(embed_dim, embed_dim)

    self.ca_q = nn.Linear(embed_dim, embed_dim)
    self.ca_kv = nn.Linear(embed_dim, 2 * embed_dim)
    self.ca_out = nn.Linear(embed_dim, embed_dim)

    self.feed_forward = SwiGLU(embed_dim, ff_dim)

    self.rmsnorm1 = RMSNorm(embed_dim)
    self.rmsnorm2 = RMSNorm(embed_dim)
    self.rmsnorm3 = RMSNorm(embed_dim)
    self.cond_norm = RMSNorm(embed_dim)
    self.rope = RoPEPositionalEncoding(embed_dim)

  def _add_norm(
    self, x: torch.Tensor, residual: torch.Tensor, norm: RMSNorm
  ) -> tuple[torch.Tensor, torch.Tensor]:
    out_bf16 = bool(self.fp32_residual_fallback and residual.dtype == torch.bfloat16)
    if self.use_fused_add_rmsnorm:
      return fused_add_rms_norm(
        x, residual, norm.scale, norm.eps, out_dtype_bf16=out_bf16
      )
    new_x = x + residual
    out = norm(new_x)
    if out_bf16:
      out = out.to(torch.bfloat16)
    return out, new_x

  def forward(
    self,
    x: torch.Tensor,
    c: torch.Tensor,
    bias_mask: torch.Tensor | None = None,
    last_token_only: bool = False,
  ) -> torch.Tensor:
    out = self._forward_impl(
      x,
      c,
      bias_mask=bias_mask,
      last_token_only=last_token_only,
      prev_residual=None,
      return_split_ff=False,
    )
    assert isinstance(out, torch.Tensor)
    return out

  def _forward_impl(
    self,
    x: torch.Tensor,
    c: torch.Tensor,
    bias_mask: torch.Tensor | None = None,
    last_token_only: bool = False,
    *,
    prev_residual: torch.Tensor | None = None,
    return_split_ff: bool = False,
  ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    B, S, D = x.shape
    T = c.shape[1]
    H, HD = self.num_heads, self.head_dim

    if prev_residual is not None and self.use_fused_add_rmsnorm:
      if S > self.rope.cos_cached.shape[1]:
        self.rope._build_cache(S, x.device)
      out_bf16 = bool(
        self.fp32_residual_fallback and prev_residual.dtype == torch.bfloat16
      )
      x_norm, x_rope, x = fused_add_rmsnorm_rope(
        x,
        prev_residual,
        self.rmsnorm1.scale,
        self.rope.cos_cached,
        self.rope.sin_cached,
        self.rmsnorm1.eps,
        out_dtype_bf16=out_bf16,
      )
    else:
      if prev_residual is not None:
        x = x + prev_residual
      x_norm = self.rmsnorm1(x)
      if (
        self.fp32_residual_fallback
        and x.is_cuda
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
      ):
        x_norm = x_norm.to(torch.bfloat16)
      x_rope = self.rope(x_norm)

    if last_token_only:
      # 100% mathematically identical to computing all S tokens and slicing [:, -1:, :]!
      q_last = F.linear(
        x_rope[:, -1:, :], self.sa_qk.weight[:D], self.sa_qk.bias[:D]
      ).view(B, 1, H, HD)
      k = F.linear(x_rope, self.sa_qk.weight[D:], self.sa_qk.bias[D:]).view(B, S, H, HD)
      v = self.sa_v(x_norm).view(B, S, H, HD)
      if can_use_triton_tiny_attn(q_last, head_dim=HD, sq=1, sk=S):
        attn_out = tiny_attn_bshd(q_last, k, v, mask_last=False).reshape(B, 1, D)
      else:
        attn_out = _attn_bshd_fallback(
          q_last, k, v, mask_last=False, scale=self.scale
        ).reshape(B, 1, D)

      x_norm2, x_last = self._add_norm(
        x[:, -1:, :], self.sa_out(attn_out), self.rmsnorm2
      )
      c_norm = self.cond_norm(c)
      q2 = self.ca_q(x_norm2).view(B, 1, H, HD)
      kv2 = self.ca_kv(c_norm)
      if can_use_triton_tiny_attn(q2, head_dim=HD, sq=1, sk=T):
        ca_out = tiny_attn_bshd_fused_kv(q2, kv2, mask_last=False).reshape(B, 1, D)
      else:
        k2, v2 = kv2.chunk(2, dim=-1)
        ca_out = _attn_bshd_fallback(
          q2,
          k2.view(B, T, H, HD),
          v2.view(B, T, H, HD),
          mask_last=False,
          scale=self.scale,
        ).reshape(B, 1, D)
      x_norm3, x_last = self._add_norm(x_last, self.ca_out(ca_out), self.rmsnorm3)
      ff_out = self.feed_forward(x_norm3)
      if return_split_ff:
        return x_last, ff_out
      return x_last + ff_out

    qk = self.sa_qk(x_rope)
    v = self.sa_v(x_norm).view(B, S, H, HD)
    if can_use_triton_tiny_attn(qk, head_dim=HD, sq=S, sk=S):
      attn_out = tiny_attn_bshd_fused_qk(qk, v, mask_last=True).reshape(B, S, D)
    else:
      q, k = qk.chunk(2, dim=-1)
      attn_out = _attn_bshd_fallback(
        q.view(B, S, H, HD),
        k.view(B, S, H, HD),
        v,
        mask_last=True,
        scale=self.scale,
        bias_mask=bias_mask,
      ).reshape(B, S, D)

    x_norm2, x = self._add_norm(x, self.sa_out(attn_out), self.rmsnorm2)
    c_norm = self.cond_norm(c)
    q2 = self.ca_q(x_norm2).view(B, S, H, HD)
    kv2 = self.ca_kv(c_norm)
    if can_use_triton_tiny_attn(q2, head_dim=HD, sq=S, sk=T):
      ca_out = tiny_attn_bshd_fused_kv(q2, kv2, mask_last=False).reshape(B, S, D)
    else:
      k2, v2 = kv2.chunk(2, dim=-1)
      ca_out = _attn_bshd_fallback(
        q2,
        k2.view(B, T, H, HD),
        v2.view(B, T, H, HD),
        mask_last=False,
        scale=self.scale,
      ).reshape(B, S, D)

    x_norm3, x = self._add_norm(x, self.ca_out(ca_out), self.rmsnorm3)
    ff_out = self.feed_forward(x_norm3)
    if return_split_ff:
      return x, ff_out
    return x + ff_out


class TaskEmbedder(nn.Module):
  W: torch.Tensor

  def __init__(
    self, task_obs_dim, embedding_dim, reduced_task_dim=None, hidden_dims=None
  ):
    super().__init__()
    self._has_reduced = reduced_task_dim is not None
    if reduced_task_dim is not None:
      self.task_projection = self._build_task_projection(
        task_obs_dim, reduced_task_dim, hidden_dims
      )
      A = torch.randn(embedding_dim, reduced_task_dim, dtype=torch.float)
      Q, R = torch.linalg.qr(A, mode="reduced")
      diag = torch.sign(torch.diag(R))
      diag[diag == 0] = 1.0
      self.register_buffer("W", Q * diag)
      self._forward_method = self._reduced_task_projection
    else:
      self.task_projection = self._build_task_projection(
        task_obs_dim, embedding_dim, hidden_dims
      )
      self._forward_method = self._normal_task_projection

  def _build_task_projection(self, input_dim, output_dim, hidden_dims=None):
    if not hidden_dims:
      return nn.Linear(input_dim, output_dim)
    layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dims[0]), nn.ELU()]
    for i in range(len(hidden_dims) - 1):
      layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
      layers.append(nn.ELU())
    layers.append(nn.Linear(hidden_dims[-1], output_dim))
    return nn.Sequential(*layers)

  def _reduced_task_projection(self, task_obs):
    reduced = self.task_projection(task_obs)
    return torch.matmul(reduced, self.W.to(reduced.dtype).T)

  def _normal_task_projection(self, task_obs):
    return self.task_projection(task_obs)

  def forward(
    self,
    task_obs: torch.Tensor,
    mode_obs: torch.Tensor | None = None,
  ) -> torch.Tensor:
    if mode_obs is None:
      return self._forward_method(task_obs)
    # A3c zero-cat split-weight linear projection: avoids allocating (B, T, 267) cat buffer
    # while keeping the exact task_projection.weight (D_out, 267) parameter for hot-reload!
    if isinstance(self.task_projection, nn.Linear):
      w = self.task_projection.weight
      b = self.task_projection.bias
      n_task = task_obs.shape[-1]
      out = F.linear(task_obs, w[:, :n_task], b)
      mode_proj = F.linear(mode_obs.to(dtype=task_obs.dtype), w[:, n_task:])
      if mode_proj.dim() == 2 and out.dim() == 3:
        mode_proj = mode_proj.unsqueeze(-2)
      out = out + mode_proj
      if self._has_reduced:
        return torch.matmul(out, self.W.to(out.dtype).T)
      return out
    if mode_obs.dim() == 2 and task_obs.dim() == 3:
      mode_obs = mode_obs.unsqueeze(-2).expand(-1, task_obs.shape[-2], -1)
    return self._forward_method(
      torch.cat([task_obs, mode_obs.to(dtype=task_obs.dtype)], dim=-1)
    )

  def init_weights(self):
    for m in self.modules():
      if isinstance(m, nn.Linear):
        std = 1.0 / math.sqrt(m.weight.size(1))
        nn.init.normal_(m.weight, mean=0.0, std=std)
        if m.bias is not None:
          nn.init.zeros_(m.bias)


class HumanoidTransformer(nn.Module):
  _bmask_6: torch.Tensor

  def __init__(
    self,
    prop_obs_dim: int,
    action_dim: int,
    output_dim: int,
    embed_dim: int = 256,
    num_heads: int = 4,
    ff_dim: int = 256,
    num_layers: int = 4,
    *,
    use_fused_add_rmsnorm: bool = True,
    fp32_residual_fallback: bool = False,
  ):
    super().__init__()
    self.prop_obs_dim = prop_obs_dim
    self.action_dim = action_dim
    self.embed_dim = embed_dim
    self.head_dim = embed_dim // num_heads
    self.use_fused_add_rmsnorm = bool(use_fused_add_rmsnorm)
    self.fp32_residual_fallback = bool(fp32_residual_fallback)

    self.prop_projection = nn.Linear(prop_obs_dim, embed_dim)
    self.action_projection = nn.Linear(action_dim, embed_dim)
    self.empty_embedding = nn.Parameter(torch.randn(1, 1, embed_dim))

    self.transformer_blocks = nn.ModuleList(
      [
        HumanoidTransformerBlock(
          embed_dim,
          num_heads,
          ff_dim,
          use_fused_add_rmsnorm=use_fused_add_rmsnorm,
          fp32_residual_fallback=fp32_residual_fallback,
        )
        for _ in range(num_layers)
      ]
    )
    self.final_norm = RMSNorm(embed_dim)
    self.projection_head = nn.Linear(embed_dim, output_dim)

    # Fallback bias mask for non-CUDA / non-Triton / head_dim != 64 / S > 16.
    bmask6 = torch.zeros((1, 1, 6, 6), dtype=torch.float32)
    bmask6[:, :, :-1, -1] = -1.0e9
    self.register_buffer("_bmask_6", bmask6, persistent=False)

  def _get_bias_mask(
    self, seq_len: int, device: torch.device, dtype: torch.dtype
  ) -> torch.Tensor:
    if seq_len == 6:
      return self._bmask_6.to(device=device, dtype=dtype)
    m = torch.zeros((1, 1, seq_len, seq_len), dtype=dtype, device=device)
    m[:, :, :-1, -1] = -1.0e9
    return m

  def forward(
    self,
    prop_obs: torch.Tensor,
    action_obs: torch.Tensor,
    task_tokens: torch.Tensor,
  ) -> torch.Tensor:
    batch_size = prop_obs.shape[0]
    p = self.prop_projection(prop_obs)
    a = self.action_projection(action_obs[:, 1:])

    # Under BF16 (range 3.39e38), cast empty_embedding to p.dtype so torch.cat does not
    # silently promote the entire 6-layer residual stream to FP32 (-2.64 s/iter on XXXL-6L),
    # unless fp32_residual_fallback=True is requested.
    # Under FP16 (max 65,504), keep residual stream FP32 so >65k SwiGLU outputs never overflow.
    empty_emb = (
      self.empty_embedding.to(dtype=p.dtype)
      if (p.dtype == torch.bfloat16 and not self.fp32_residual_fallback)
      else self.empty_embedding
    )
    if a.shape[1] > 0:
      inter = torch.stack((p[:, :-1, :], a), dim=2).flatten(1, 2)
      x = torch.cat(
        (inter, p[:, -1:, :], empty_emb.expand(batch_size, -1, -1)),
        dim=1,
      )
    else:
      x = torch.cat((p, empty_emb.expand(batch_size, -1, -1)), dim=1)

    # Bug 4 fix: only omit bias_mask when Triton TinyAttn will actually run!
    use_triton_sa = can_use_triton_tiny_attn(
      x, head_dim=self.head_dim, sq=x.shape[1], sk=x.shape[1]
    )
    bias_mask = (
      None if use_triton_sa else self._get_bias_mask(x.shape[1], x.device, x.dtype)
    )
    num_layers = len(self.transformer_blocks)
    ff_out: torch.Tensor | None = None
    for i, blk in enumerate(self.transformer_blocks):
      assert isinstance(blk, HumanoidTransformerBlock)
      is_last = i == num_layers - 1
      # Preserve exact 4-arg blk.forward signature if monkey-patched or hooked externally.
      use_split = (
        self.use_fused_add_rmsnorm
        and type(blk).forward is HumanoidTransformerBlock.forward
        and "forward" not in blk.__dict__
        and not blk._forward_hooks
        and not blk._forward_pre_hooks
      )
      if use_split:
        out = blk._forward_impl(
          x,
          task_tokens,
          bias_mask=bias_mask,
          last_token_only=is_last,
          prev_residual=ff_out,
          return_split_ff=True,
        )
        x, ff_out = cast(tuple[torch.Tensor, torch.Tensor], out)
      else:
        if ff_out is not None:
          x = x + ff_out
          ff_out = None
        x = blk(
          x,
          task_tokens,
          bias_mask=bias_mask,
          last_token_only=is_last,
        )
    if ff_out is not None:
      out_bf16 = bool(self.fp32_residual_fallback and ff_out.dtype == torch.bfloat16)
      x_last, _ = fused_add_rms_norm(
        x[:, -1, :],
        ff_out[:, -1, :],
        self.final_norm.scale,
        self.final_norm.eps,
        out_dtype_bf16=out_bf16,
      )
    else:
      x_last = self.final_norm(x[:, -1, :])
    return self.projection_head(x_last)

  @torch.no_grad()
  def init_weights(self, head_init_val=None):
    L = len(self.transformer_blocks)
    res_scale = 1.0 / math.sqrt(2.0 * L)
    for m in self.modules():
      if isinstance(m, RMSNorm):
        nn.init.ones_(m.scale)
      elif isinstance(m, nn.Linear):
        std = 1.0 / math.sqrt(m.weight.size(1))
        nn.init.normal_(m.weight, mean=0.0, std=std)
        if m.bias is not None:
          nn.init.zeros_(m.bias)
    for blk in self.transformer_blocks:
      assert isinstance(blk, HumanoidTransformerBlock)
      blk.sa_out.weight.mul_(res_scale)
      blk.ca_out.weight.mul_(res_scale)
      blk.feed_forward.output.weight.mul_(res_scale)
    nn.init.trunc_normal_(self.empty_embedding, std=0.02)
    nn.init.zeros_(self.projection_head.weight)
    if head_init_val is not None:
      self.projection_head.bias.copy_(head_init_val)
    else:
      nn.init.zeros_(self.projection_head.bias)
