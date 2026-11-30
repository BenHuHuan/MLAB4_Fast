"""Register-resident Triton Fused Tiny-Sequence Attention v2 (S <= 16, head_dim = 64).

Key features (Blackwell RTX PRO 6000 sm_120 + Colab T4/L4/A100 + CPU compatible):
  - Lazy Triton import with exact PyTorch math fallback on CPU / macOS / non-Triton.
  - Explicit ``USE_IEEE`` compile-time switch using ``input_precision="ieee"`` for
    strict 23-bit IEEE 754 FP32 parity (~1.5e-6 max diff vs eager FP32 math),
    while supporting TF32, FP16, and BF16 Tensor Core MMA with FP32 accumulation.
  - Zero-copy ``fused_qk`` and ``fused_kv`` backward paths that write ``(dQ, dK)``
    and ``(dK, dV)`` directly into contiguous ``dqk`` / ``dkv`` buffers, eliminating
    autograd ``torch.cat`` copies on ``sa_qk`` and ``ca_kv``.
  - Registered via ``torch.library.custom_op`` for zero-graph-break ``torch.compile``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
  import triton
  import triton.language as tl

  HAS_TRITON = True
except Exception:  # pragma: no cover - CPU/macOS/non-Triton fallback
  triton = None  # type: ignore[assignment]
  tl = None  # type: ignore[assignment]
  HAS_TRITON = False


def _default_use_ieee(dtype: torch.dtype) -> bool:
  """Honor strict IEEE FP32 contract unless TF32 is explicitly enabled."""
  if dtype != torch.float32:
    return False
  return (
    torch.get_float32_matmul_precision() == "highest"
    and not torch.backends.cuda.matmul.allow_tf32
  )


def can_use_triton_tiny_attn(
  q: torch.Tensor,
  *,
  head_dim: int,
  sq: int,
  sk: int,
) -> bool:
  return HAS_TRITON and q.is_cuda and head_dim == 64 and 1 <= sq <= 16 and 1 <= sk <= 16


def _math_attn_bshd(
  q: torch.Tensor,
  k: torch.Tensor,
  v: torch.Tensor,
  *,
  mask_last: bool,
) -> torch.Tensor:
  """Exact PyTorch math fallback in (B, S, H, D) layout with FP32 softmax stability."""
  sq, sk, d = q.shape[1], k.shape[1], q.shape[-1]
  scale = 1.0 / math.sqrt(d)
  qt = q.transpose(1, 2)
  kt = k.transpose(1, 2)
  vt = v.transpose(1, 2)
  scores = torch.matmul(qt, kt.transpose(-2, -1)).float() * scale
  if mask_last and sq > 1:
    mask = torch.zeros((1, 1, sq, sk), dtype=torch.bool, device=q.device)
    mask[:, :, :-1, -1] = True
    scores = scores.masked_fill(mask, -1.0e9)
  probs = F.softmax(scores, dim=-1).to(v.dtype)
  return torch.matmul(probs, vt).transpose(1, 2).contiguous()


if HAS_TRITON:

  @triton.jit
  def _tiny_attn_bshd_fwd_kernel(
    Q,
    K,
    V,
    Out,
    LSE,
    H: tl.constexpr,
    q_sb,
    q_ss,
    q_sh,
    q_sd,
    k_sb,
    k_ss,
    k_sh,
    k_sd,
    v_sb,
    v_ss,
    v_sh,
    v_sd,
    o_sb,
    o_ss,
    o_sh,
    o_sd,
    lse_sbh,
    lse_ss,
    scale,
    MASK_LAST: tl.constexpr,
    USE_IEEE: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
  ):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    offs_q = tl.arange(0, BLOCK_S)
    offs_k = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_q < SQ
    k_mask = offs_k < SK

    q = tl.load(
      Q + b * q_sb + h * q_sh + offs_q[:, None] * q_ss + offs_d[None, :] * q_sd,
      mask=q_mask[:, None],
      other=0.0,
    )
    k = tl.load(
      K + b * k_sb + h * k_sh + offs_k[:, None] * k_ss + offs_d[None, :] * k_sd,
      mask=k_mask[:, None],
      other=0.0,
    )
    v = tl.load(
      V + b * v_sb + h * v_sh + offs_k[:, None] * v_ss + offs_d[None, :] * v_sd,
      mask=k_mask[:, None],
      other=0.0,
    )

    if USE_IEEE:
      scores = (
        tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32) * scale
      )
    else:
      scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale

    valid_k = offs_k[None, :] < SK
    if MASK_LAST:
      valid_k = valid_k & ~((offs_q[:, None] < SQ - 1) & (offs_k[None, :] == SK - 1))
    scores = tl.where(valid_k, scores, -1.0e9)

    m = tl.max(scores, axis=1)
    p_unnorm = tl.exp(scores - m[:, None])
    p_unnorm = tl.where(valid_k, p_unnorm, 0.0)
    l_sum = tl.sum(p_unnorm, axis=1)
    lse = m + tl.log(l_sum)
    p = p_unnorm / l_sum[:, None]

    p_cast = p.to(v.dtype)
    if USE_IEEE:
      out = tl.dot(p_cast, v, input_precision="ieee", out_dtype=tl.float32)
    else:
      out = tl.dot(p_cast, v, out_dtype=tl.float32)

    tl.store(
      Out + b * o_sb + h * o_sh + offs_q[:, None] * o_ss + offs_d[None, :] * o_sd,
      out.to(Out.dtype.element_ty),
      mask=q_mask[:, None],
    )
    tl.store(LSE + pid * lse_sbh + offs_q * lse_ss, lse, mask=q_mask)

  @triton.jit
  def _tiny_attn_bshd_bwd_kernel(
    Q,
    K,
    V,
    Out,
    dOut,
    LSE,
    dQ,
    dK,
    dV,
    H: tl.constexpr,
    q_sb,
    q_ss,
    q_sh,
    q_sd,
    k_sb,
    k_ss,
    k_sh,
    k_sd,
    v_sb,
    v_ss,
    v_sh,
    v_sd,
    o_sb,
    o_ss,
    o_sh,
    o_sd,
    do_sb,
    do_ss,
    do_sh,
    do_sd,
    lse_sbh,
    lse_ss,
    dq_sb,
    dq_ss,
    dq_sh,
    dq_sd,
    dk_sb,
    dk_ss,
    dk_sh,
    dk_sd,
    dv_sb,
    dv_ss,
    dv_sh,
    dv_sd,
    scale,
    MASK_LAST: tl.constexpr,
    USE_IEEE: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
  ):
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    offs_q = tl.arange(0, BLOCK_S)
    offs_k = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = offs_q < SQ
    k_mask = offs_k < SK

    q = tl.load(
      Q + b * q_sb + h * q_sh + offs_q[:, None] * q_ss + offs_d[None, :] * q_sd,
      mask=q_mask[:, None],
      other=0.0,
    )
    k = tl.load(
      K + b * k_sb + h * k_sh + offs_k[:, None] * k_ss + offs_d[None, :] * k_sd,
      mask=k_mask[:, None],
      other=0.0,
    )
    v = tl.load(
      V + b * v_sb + h * v_sh + offs_k[:, None] * v_ss + offs_d[None, :] * v_sd,
      mask=k_mask[:, None],
      other=0.0,
    )
    o = tl.load(
      Out + b * o_sb + h * o_sh + offs_q[:, None] * o_ss + offs_d[None, :] * o_sd,
      mask=q_mask[:, None],
      other=0.0,
    )
    do = tl.load(
      dOut + b * do_sb + h * do_sh + offs_q[:, None] * do_ss + offs_d[None, :] * do_sd,
      mask=q_mask[:, None],
      other=0.0,
    )
    lse = tl.load(LSE + pid * lse_sbh + offs_q * lse_ss, mask=q_mask, other=0.0)

    if USE_IEEE:
      scores = (
        tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32) * scale
      )
    else:
      scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * scale
    valid = (offs_q[:, None] < SQ) & (offs_k[None, :] < SK)
    if MASK_LAST:
      valid = valid & ~((offs_q[:, None] < SQ - 1) & (offs_k[None, :] == SK - 1))
    p = tl.where(valid, tl.exp(scores - lse[:, None]), 0.0)

    p_cast = p.to(do.dtype)
    if USE_IEEE:
      dv = tl.dot(tl.trans(p_cast), do, input_precision="ieee", out_dtype=tl.float32)
    else:
      dv = tl.dot(tl.trans(p_cast), do, out_dtype=tl.float32)

    delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
    if USE_IEEE:
      dp = tl.dot(do, tl.trans(v), input_precision="ieee", out_dtype=tl.float32)
    else:
      dp = tl.dot(do, tl.trans(v), out_dtype=tl.float32)
    ds = tl.where(valid, p * (dp - delta[:, None]) * scale, 0.0)

    ds_cast = ds.to(k.dtype)
    if USE_IEEE:
      dq = tl.dot(ds_cast, k, input_precision="ieee", out_dtype=tl.float32)
      dk = tl.dot(tl.trans(ds_cast), q, input_precision="ieee", out_dtype=tl.float32)
    else:
      dq = tl.dot(ds_cast, k, out_dtype=tl.float32)
      dk = tl.dot(tl.trans(ds_cast), q, out_dtype=tl.float32)

    tl.store(
      dQ + b * dq_sb + h * dq_sh + offs_q[:, None] * dq_ss + offs_d[None, :] * dq_sd,
      dq.to(dQ.dtype.element_ty),
      mask=q_mask[:, None],
    )
    tl.store(
      dK + b * dk_sb + h * dk_sh + offs_k[:, None] * dk_ss + offs_d[None, :] * dk_sd,
      dk.to(dK.dtype.element_ty),
      mask=k_mask[:, None],
    )
    tl.store(
      dV + b * dv_sb + h * dv_sh + offs_k[:, None] * dv_ss + offs_d[None, :] * dv_sd,
      dv.to(dV.dtype.element_ty),
      mask=k_mask[:, None],
    )

  def _launch_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    B, SQ, H, D = q.shape
    SK = k.shape[1]
    assert D == 64 and SQ <= 16 and SK <= 16, (
      f"Expected D=64, SQ,SK<=16; got {q.shape}, {k.shape}"
    )
    out = torch.empty((B, SQ, H, D), device=q.device, dtype=q.dtype)
    lse = torch.empty((B * H, SQ), device=q.device, dtype=torch.float32)
    scale = 1.0 / math.sqrt(D)
    eff_ieee = bool(use_ieee and q.dtype == torch.float32)
    _tiny_attn_bshd_fwd_kernel[(B * H,)](
      q,
      k,
      v,
      out,
      lse,
      H,
      q.stride(0),
      q.stride(1),
      q.stride(2),
      q.stride(3),
      k.stride(0),
      k.stride(1),
      k.stride(2),
      k.stride(3),
      v.stride(0),
      v.stride(1),
      v.stride(2),
      v.stride(3),
      out.stride(0),
      out.stride(1),
      out.stride(2),
      out.stride(3),
      lse.stride(0),
      lse.stride(1),
      scale,
      MASK_LAST=mask_last,
      USE_IEEE=eff_ieee,
      SQ=SQ,
      SK=SK,
      BLOCK_S=16,
      BLOCK_D=64,
      num_warps=2,
    )
    return out, lse

  def _launch_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> None:
    B, SQ, H, D = q.shape
    SK = k.shape[1]
    scale = 1.0 / math.sqrt(D)
    eff_ieee = bool(use_ieee and q.dtype == torch.float32)
    _tiny_attn_bshd_bwd_kernel[(B * H,)](
      q,
      k,
      v,
      out,
      dout,
      lse,
      dq,
      dk,
      dv,
      H,
      q.stride(0),
      q.stride(1),
      q.stride(2),
      q.stride(3),
      k.stride(0),
      k.stride(1),
      k.stride(2),
      k.stride(3),
      v.stride(0),
      v.stride(1),
      v.stride(2),
      v.stride(3),
      out.stride(0),
      out.stride(1),
      out.stride(2),
      out.stride(3),
      dout.stride(0),
      dout.stride(1),
      dout.stride(2),
      dout.stride(3),
      lse.stride(0),
      lse.stride(1),
      dq.stride(0),
      dq.stride(1),
      dq.stride(2),
      dq.stride(3),
      dk.stride(0),
      dk.stride(1),
      dk.stride(2),
      dk.stride(3),
      dv.stride(0),
      dv.stride(1),
      dv.stride(2),
      dv.stride(3),
      scale,
      MASK_LAST=mask_last,
      USE_IEEE=eff_ieee,
      SQ=SQ,
      SK=SK,
      BLOCK_S=16,
      BLOCK_D=64,
      num_warps=2,
    )

  # ---- 1. Standard separate (Q, K, V) custom_op ----
  @torch.library.custom_op("scalebfm::tiny_attn_bshd_fwd", mutates_args=())
  def _tiny_attn_bshd_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_fwd(q, k, v, mask_last, use_ieee)

  @_tiny_attn_bshd_fwd_op.register_fake
  def _tiny_attn_bshd_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    B, SQ, H, D = q.shape
    return (
      torch.empty((B, SQ, H, D), device=q.device, dtype=q.dtype),
      torch.empty((B * H, SQ), device=q.device, dtype=torch.float32),
    )

  @torch.library.custom_op("scalebfm::tiny_attn_bshd_bwd", mutates_args=())
  def _tiny_attn_bshd_bwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, SQ, H, D = q.shape
    SK = k.shape[1]
    dq = torch.empty((B, SQ, H, D), device=q.device, dtype=q.dtype)
    dk = torch.empty((B, SK, H, D), device=k.device, dtype=k.dtype)
    dv = torch.empty((B, SK, H, D), device=v.device, dtype=v.dtype)
    _launch_bwd(q, k, v, out, dout, lse, dq, dk, dv, mask_last, use_ieee)
    return dq, dk, dv

  @_tiny_attn_bshd_bwd_op.register_fake
  def _tiny_attn_bshd_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, SQ, H, D = q.shape
    SK = k.shape[1]
    return (
      torch.empty((B, SQ, H, D), device=q.device, dtype=q.dtype),
      torch.empty((B, SK, H, D), device=k.device, dtype=k.dtype),
      torch.empty((B, SK, H, D), device=v.device, dtype=v.dtype),
    )

  def _setup_ctx_std(ctx, inputs, output):
    q, k, v, mask_last, use_ieee = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse)
    ctx.mask_last = mask_last
    ctx.use_ieee = use_ieee

  def _bwd_std(ctx, dout, _dlse):
    q, k, v, out, lse = ctx.saved_tensors
    dq, dk, dv = _tiny_attn_bshd_bwd_op(
      q, k, v, out, dout, lse, ctx.mask_last, ctx.use_ieee
    )
    return dq, dk, dv, None, None

  _tiny_attn_bshd_fwd_op.register_autograd(_bwd_std, setup_context=_setup_ctx_std)

  # ---- 2. L4 Zero-copy fused_qk custom_op: qk is (B, S, 2 * H * 64) ----
  @torch.library.custom_op("scalebfm::tiny_attn_bshd_fused_qk_fwd", mutates_args=())
  def _tiny_attn_fused_qk_fwd_op(
    qk: torch.Tensor,
    v: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    B, S, two_d = qk.shape
    D_emb = two_d // 2
    H = v.shape[2]
    HD = v.shape[3]
    q = qk[..., :D_emb].view(B, S, H, HD)
    k = qk[..., D_emb:].view(B, S, H, HD)
    return _launch_fwd(q, k, v, mask_last, use_ieee)

  @_tiny_attn_fused_qk_fwd_op.register_fake
  def _tiny_attn_fused_qk_fwd_fake(
    qk: torch.Tensor,
    v: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    B, S = qk.shape[0], qk.shape[1]
    H, HD = v.shape[2], v.shape[3]
    return (
      torch.empty((B, S, H, HD), device=qk.device, dtype=qk.dtype),
      torch.empty((B * H, S), device=qk.device, dtype=torch.float32),
    )

  @torch.library.custom_op("scalebfm::tiny_attn_bshd_fused_qk_bwd", mutates_args=())
  def _tiny_attn_fused_qk_bwd_op(
    qk: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    B, S, two_d = qk.shape
    D_emb = two_d // 2
    H, HD = v.shape[2], v.shape[3]
    q = qk[..., :D_emb].view(B, S, H, HD)
    k = qk[..., D_emb:].view(B, S, H, HD)
    dqk = torch.empty((B, S, two_d), device=qk.device, dtype=qk.dtype)
    dq = dqk[..., :D_emb].view(B, S, H, HD)
    dk = dqk[..., D_emb:].view(B, S, H, HD)
    dv = torch.empty((B, S, H, HD), device=v.device, dtype=v.dtype)
    _launch_bwd(q, k, v, out, dout, lse, dq, dk, dv, mask_last, use_ieee)
    return dqk, dv

  @_tiny_attn_fused_qk_bwd_op.register_fake
  def _tiny_attn_fused_qk_bwd_fake(
    qk: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return (
      torch.empty_like(qk),
      torch.empty_like(v),
    )

  def _setup_ctx_qk(ctx, inputs, output):
    qk, v, mask_last, use_ieee = inputs
    out, lse = output
    ctx.save_for_backward(qk, v, out, lse)
    ctx.mask_last = mask_last
    ctx.use_ieee = use_ieee

  def _bwd_qk(ctx, dout, _dlse):
    qk, v, out, lse = ctx.saved_tensors
    dqk, dv = _tiny_attn_fused_qk_bwd_op(
      qk, v, out, dout, lse, ctx.mask_last, ctx.use_ieee
    )
    return dqk, dv, None, None

  _tiny_attn_fused_qk_fwd_op.register_autograd(_bwd_qk, setup_context=_setup_ctx_qk)

  # ---- 3. L4 Zero-copy fused_kv custom_op: kv is (B, T, 2 * H * 64) ----
  @torch.library.custom_op("scalebfm::tiny_attn_bshd_fused_kv_fwd", mutates_args=())
  def _tiny_attn_fused_kv_fwd_op(
    q: torch.Tensor,
    kv: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, two_d = kv.shape
    D_emb = two_d // 2
    H, HD = q.shape[2], q.shape[3]
    k = kv[..., :D_emb].view(B, T, H, HD)
    v = kv[..., D_emb:].view(B, T, H, HD)
    return _launch_fwd(q, k, v, mask_last, use_ieee)

  @_tiny_attn_fused_kv_fwd_op.register_fake
  def _tiny_attn_fused_kv_fwd_fake(
    q: torch.Tensor,
    kv: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    B, SQ, H, HD = q.shape
    return (
      torch.empty((B, SQ, H, HD), device=q.device, dtype=q.dtype),
      torch.empty((B * H, SQ), device=q.device, dtype=torch.float32),
    )

  @torch.library.custom_op("scalebfm::tiny_attn_bshd_fused_kv_bwd", mutates_args=())
  def _tiny_attn_fused_kv_bwd_op(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, two_d = kv.shape
    D_emb = two_d // 2
    H, HD = q.shape[2], q.shape[3]
    k = kv[..., :D_emb].view(B, T, H, HD)
    v = kv[..., D_emb:].view(B, T, H, HD)
    dq = torch.empty_like(q)
    dkv = torch.empty((B, T, two_d), device=kv.device, dtype=kv.dtype)
    dk = dkv[..., :D_emb].view(B, T, H, HD)
    dv = dkv[..., D_emb:].view(B, T, H, HD)
    _launch_bwd(q, k, v, out, dout, lse, dq, dk, dv, mask_last, use_ieee)
    return dq, dkv

  @_tiny_attn_fused_kv_bwd_op.register_fake
  def _tiny_attn_fused_kv_bwd_fake(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    mask_last: bool,
    use_ieee: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return (
      torch.empty_like(q),
      torch.empty_like(kv),
    )

  def _setup_ctx_kv(ctx, inputs, output):
    q, kv, mask_last, use_ieee = inputs
    out, lse = output
    ctx.save_for_backward(q, kv, out, lse)
    ctx.mask_last = mask_last
    ctx.use_ieee = use_ieee

  def _bwd_kv(ctx, dout, _dlse):
    q, kv, out, lse = ctx.saved_tensors
    dq, dkv = _tiny_attn_fused_kv_bwd_op(
      q, kv, out, dout, lse, ctx.mask_last, ctx.use_ieee
    )
    return dq, dkv, None, None

  _tiny_attn_fused_kv_fwd_op.register_autograd(_bwd_kv, setup_context=_setup_ctx_kv)


def tiny_attn_bshd(
  q: torch.Tensor,
  k: torch.Tensor,
  v: torch.Tensor,
  mask_last: bool = False,
  use_ieee: bool | None = None,
) -> torch.Tensor:
  """Register-resident Triton BSHD tiny attention with automatic math fallback."""
  if can_use_triton_tiny_attn(q, head_dim=q.shape[-1], sq=q.shape[1], sk=k.shape[1]):
    eff_ieee = _default_use_ieee(q.dtype) if use_ieee is None else bool(use_ieee)
    out, _ = _tiny_attn_bshd_fwd_op(q, k, v, mask_last, eff_ieee)
    return out
  return _math_attn_bshd(q, k, v, mask_last=mask_last)


def tiny_attn_bshd_fused_qk(
  qk: torch.Tensor,
  v: torch.Tensor,
  mask_last: bool = False,
  use_ieee: bool | None = None,
) -> torch.Tensor:
  """Zero-copy fused QK self-attention: ``qk`` shape ``(B, S, 2*H*HD)``, ``v`` ``(B, S, H, HD)``."""
  B, S, two_d = qk.shape
  D_emb = two_d // 2
  H, HD = v.shape[2], v.shape[3]
  if can_use_triton_tiny_attn(qk, head_dim=HD, sq=S, sk=S):
    eff_ieee = _default_use_ieee(qk.dtype) if use_ieee is None else bool(use_ieee)
    out, _ = _tiny_attn_fused_qk_fwd_op(qk, v, mask_last, eff_ieee)
    return out
  q = qk[..., :D_emb].view(B, S, H, HD)
  k = qk[..., D_emb:].view(B, S, H, HD)
  return _math_attn_bshd(q, k, v, mask_last=mask_last)


def tiny_attn_bshd_fused_kv(
  q: torch.Tensor,
  kv: torch.Tensor,
  mask_last: bool = False,
  use_ieee: bool | None = None,
) -> torch.Tensor:
  """Zero-copy fused KV cross-attention: ``q`` ``(B, SQ, H, HD)``, ``kv`` ``(B, T, 2*H*HD)``."""
  B, T, two_d = kv.shape
  D_emb = two_d // 2
  H, HD = q.shape[2], q.shape[3]
  if can_use_triton_tiny_attn(q, head_dim=HD, sq=q.shape[1], sk=T):
    eff_ieee = _default_use_ieee(q.dtype) if use_ieee is None else bool(use_ieee)
    out, _ = _tiny_attn_fused_kv_fwd_op(q, kv, mask_last, eff_ieee)
    return out
  k = kv[..., :D_emb].view(B, T, H, HD)
  v = kv[..., D_emb:].view(B, T, H, HD)
  return _math_attn_bshd(q, k, v, mask_last=mask_last)
