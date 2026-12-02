# pyright: reportInvalidTypeForm=false, reportMissingImports=false
"""Zero-atomic persistent Triton Fused Add+RMSNorm & Add+RMSNorm+RoPE for ScaleBFM (L6 + A3a).

Architecture highlights:
  - ``fused_add_rms_norm`` fuses ``new_x = x + residual`` and ``out = rms_norm(new_x, weight, eps)``
    into a single HBM pass, with optional ``out_dtype_bf16=True`` for FP32 residual stream +
    direct BF16 normalized output (``fp32_residual_fallback``).
  - ``fused_add_rmsnorm_rope`` (A3a) additionally fuses interleaved ScaleBFM RoPE across
    inter-block boundaries: ``new_x = x + ff_out -> x_norm = rms_norm(new_x) -> x_rope = rope(x_norm)``
    in ONE persistent HBM pass (and exact inverse-RoPE + RMSNorm + residual backward!), saving
    two full ``(B, S, D)`` HBM round-trips forward and backward per inter-block boundary.
  - Zero-atomic deterministic backward via per-CTA FP32 register accumulation into ``dw_partial``.
  - Registered via ``torch.library.custom_op`` for zero-graph-break ``torch.compile`` with lazy
    Triton import + exact PyTorch fallback on CPU / non-Triton.
"""

from __future__ import annotations

import importlib
from typing import Any, cast

import torch
import torch.nn.functional as F


def _import_optional(name: str) -> Any:
  return importlib.import_module(name)


try:
  triton: Any = _import_optional("triton")
  tl: Any = _import_optional("triton.language")
  HAS_TRITON = True
except Exception:  # pragma: no cover - CPU/macOS/non-Triton fallback
  triton = cast(Any, None)
  tl = cast(Any, None)
  HAS_TRITON = False

_SM_COUNT_CACHE: dict[int, int] = {}


def _get_num_sms(device: torch.device) -> int:
  idx = device.index if device.index is not None else torch.cuda.current_device()
  sm = _SM_COUNT_CACHE.get(idx)
  if sm is None:
    sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    _SM_COUNT_CACHE[idx] = sm
  return sm


def can_use_triton_add_rms_norm(
  x: torch.Tensor,
  residual: torch.Tensor | None = None,
  weight: torch.Tensor | None = None,
) -> bool:
  if not (
    HAS_TRITON
    and x.is_cuda
    and x.ndim >= 1
    and 0 < x.shape[-1] <= 4096
    and x.numel() > 0
  ):
    return False
  if residual is not None and not (residual.is_cuda and residual.shape == x.shape):
    return False
  if weight is not None and not (
    weight.is_cuda and weight.ndim == 1 and weight.shape[0] == x.shape[-1]
  ):
    return False
  return True


def can_use_triton_add_rmsnorm_rope(
  x: torch.Tensor,
  residual: torch.Tensor,
  weight: torch.Tensor,
  cos: torch.Tensor,
  sin: torch.Tensor,
) -> bool:
  if not can_use_triton_add_rms_norm(x, residual, weight):
    return False
  if x.ndim != 3 or (x.shape[-1] % 2 != 0):
    return False
  seq_len = x.shape[1]
  half_d = x.shape[-1] // 2
  if not (cos.is_cuda and sin.is_cuda):
    return False
  if cos.shape[-1] != half_d or sin.shape[-1] != half_d:
    return False
  if cos.shape[-2] < seq_len or sin.shape[-2] < seq_len:
    return False
  return True


if HAS_TRITON:

  @triton.jit
  def _add_rms_norm_fwd_kernel(
    X,
    R,
    W,
    Out,
    NewX,
    Rstd,
    M,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    eps,
  ):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    row = pid
    while row < M:
      off = row * D + cols
      x_val = tl.load(X + off, mask=mask, other=0.0)
      r_val = tl.load(R + off, mask=mask, other=0.0)
      nx_cast = (x_val.to(tl.float32) + r_val.to(tl.float32)).to(NewX.dtype.element_ty)
      tl.store(NewX + off, nx_cast, mask=mask)

      nx_f32 = nx_cast.to(tl.float32)
      var = tl.sum(nx_f32 * nx_f32, axis=0) / D
      rstd = tl.rsqrt(var + eps)
      tl.store(Rstd + row, rstd)

      y = (nx_f32 * rstd) * w
      tl.store(Out + off, y.to(Out.dtype.element_ty), mask=mask)
      row += num_progs

  @triton.jit
  def _add_rms_norm_bwd_kernel(
    NewX,
    W,
    Rstd,
    dOut,
    dNewX,
    dX,
    dW_partial,
    M,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_DNEWX: tl.constexpr,
  ):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    row = pid
    while row < M:
      off = row * D + cols
      nx = tl.load(NewX + off, mask=mask, other=0.0).to(tl.float32)
      dy = tl.load(dOut + off, mask=mask, other=0.0).to(tl.float32)
      rstd = tl.load(Rstd + row)

      x_hat = nx * rstd
      w_dy = dy * w
      c = tl.sum(w_dy * x_hat, axis=0) / D
      dx_f32 = (w_dy - x_hat * c) * rstd
      if HAS_DNEWX:
        dx_f32 = dx_f32 + tl.load(dNewX + off, mask=mask, other=0.0).to(tl.float32)
      tl.store(dX + off, dx_f32.to(dX.dtype.element_ty), mask=mask)

      dw_acc += dy * x_hat
      row += num_progs

    tl.store(dW_partial + pid * D + cols, dw_acc, mask=mask)

  @triton.jit
  def _add_rmsnorm_rope_fwd_kernel(
    X,
    R,
    W,
    Cos,
    Sin,
    OutNorm,
    OutRope,
    NewX,
    Rstd,
    M,
    S: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF_D: tl.constexpr,
    eps,
  ):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    hcols = tl.arange(0, BLOCK_HALF_D)
    hmask = hcols < HALF_D
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    row = pid
    while row < M:
      off = row * D + cols
      x_val = tl.load(X + off, mask=mask, other=0.0)
      r_val = tl.load(R + off, mask=mask, other=0.0)
      nx_cast = (x_val.to(tl.float32) + r_val.to(tl.float32)).to(NewX.dtype.element_ty)
      tl.store(NewX + off, nx_cast, mask=mask)

      nx_f32 = nx_cast.to(tl.float32)
      var = tl.sum(nx_f32 * nx_f32, axis=0) / D
      rstd = tl.rsqrt(var + eps)
      tl.store(Rstd + row, rstd)

      y_f32 = (nx_f32 * rstd) * w
      y_cast = y_f32.to(OutNorm.dtype.element_ty)
      tl.store(OutNorm + off, y_cast, mask=mask)

      # Exact interleaved RoPE in registers via coalesced reshape + split/join.
      s = row % S
      cs_off = s * HALF_D + hcols
      cos_v = tl.load(Cos + cs_off, mask=hmask, other=1.0).to(tl.float32)
      sin_v = tl.load(Sin + cs_off, mask=hmask, other=0.0).to(tl.float32)
      y_pairs = tl.reshape(y_cast.to(tl.float32), (BLOCK_HALF_D, 2))
      y_e, y_o = tl.split(y_pairs)
      rope_e = y_e * cos_v - y_o * sin_v
      rope_o = y_e * sin_v + y_o * cos_v
      rope_full = tl.reshape(tl.join(rope_e, rope_o), (BLOCK_D,))
      tl.store(OutRope + off, rope_full.to(OutRope.dtype.element_ty), mask=mask)
      row += num_progs

  @triton.jit
  def _add_rmsnorm_rope_bwd_kernel(
    NewX,
    W,
    Rstd,
    Cos,
    Sin,
    dOutNorm,
    dOutRope,
    dNewX,
    dX,
    dW_partial,
    M,
    S: tl.constexpr,
    D: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_HALF_D: tl.constexpr,
    HAS_DNORM: tl.constexpr,
    HAS_DROPE: tl.constexpr,
    HAS_DNEWX: tl.constexpr,
  ):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < D
    hcols = tl.arange(0, BLOCK_HALF_D)
    hmask = hcols < HALF_D
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    row = pid
    while row < M:
      off = row * D + cols
      nx = tl.load(NewX + off, mask=mask, other=0.0).to(tl.float32)
      rstd = tl.load(Rstd + row)

      dy = tl.zeros((BLOCK_D,), dtype=tl.float32)
      if HAS_DNORM:
        dy = dy + tl.load(dOutNorm + off, mask=mask, other=0.0).to(tl.float32)
      if HAS_DROPE:
        dr = tl.load(dOutRope + off, mask=mask, other=0.0).to(tl.float32)
        s = row % S
        cs_off = s * HALF_D + hcols
        cos_v = tl.load(Cos + cs_off, mask=hmask, other=1.0).to(tl.float32)
        sin_v = tl.load(Sin + cs_off, mask=hmask, other=0.0).to(tl.float32)
        dr_e, dr_o = tl.split(tl.reshape(dr, (BLOCK_HALF_D, 2)))
        # Transpose of 2x2 rotation [[c, -s], [s, c]] is [[c, s], [-s, c]].
        dy_e = dr_e * cos_v + dr_o * sin_v
        dy_o = -dr_e * sin_v + dr_o * cos_v
        dy = dy + tl.reshape(tl.join(dy_e, dy_o), (BLOCK_D,))

      x_hat = nx * rstd
      w_dy = dy * w
      c = tl.sum(w_dy * x_hat, axis=0) / D
      dx_f32 = (w_dy - x_hat * c) * rstd
      if HAS_DNEWX:
        dx_f32 = dx_f32 + tl.load(dNewX + off, mask=mask, other=0.0).to(tl.float32)
      tl.store(dX + off, dx_f32.to(dX.dtype.element_ty), mask=mask)

      dw_acc += dy * x_hat
      row += num_progs

    tl.store(dW_partial + pid * D + cols, dw_acc, mask=mask)

  @torch.library.custom_op("scalebfm::add_rms_norm_fwd", mutates_args=())
  def _add_rms_norm_fwd_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype_bf16: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    r_c = residual.contiguous()
    w_c = weight.contiguous()
    orig_shape = x_c.shape
    D = orig_shape[-1]
    M = x_c.numel() // D
    new_x_dtype = torch.promote_types(x_c.dtype, r_c.dtype)
    out_dtype = torch.bfloat16 if out_dtype_bf16 else new_x_dtype
    out = torch.empty(orig_shape, device=x_c.device, dtype=out_dtype)
    new_x = torch.empty(orig_shape, device=x_c.device, dtype=new_x_dtype)
    rstd = torch.empty((M,), device=x_c.device, dtype=torch.float32)

    block_d = triton.next_power_of_2(D)
    num_sms = _get_num_sms(x_c.device)
    grid_size = min(M, 4 * num_sms)
    num_warps = 4 if block_d <= 1024 else 8
    _add_rms_norm_fwd_kernel[(grid_size,)](
      x_c,
      r_c,
      w_c,
      out,
      new_x,
      rstd,
      M,
      D=D,
      BLOCK_D=block_d,
      eps=eps,
      num_warps=num_warps,
    )
    return out, new_x, rstd

  @_add_rms_norm_fwd_op.register_fake
  def _add_rms_norm_fwd_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype_bf16: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    M = x.numel() // D
    new_x_dtype = torch.promote_types(x.dtype, residual.dtype)
    out_dtype = torch.bfloat16 if out_dtype_bf16 else new_x_dtype
    return (
      torch.empty(x.shape, device=x.device, dtype=out_dtype),
      torch.empty(x.shape, device=x.device, dtype=new_x_dtype),
      torch.empty((M,), device=x.device, dtype=torch.float32),
    )

  @torch.library.custom_op("scalebfm::add_rms_norm_bwd", mutates_args=())
  def _add_rms_norm_bwd_op(
    new_x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dout: torch.Tensor,
    dnew_x: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    nx_c = new_x.contiguous()
    w_c = weight.contiguous()
    do_c = dout.contiguous()
    has_dnewx = dnew_x is not None
    dnx_c = dnew_x.contiguous() if dnew_x is not None else do_c

    D = nx_c.shape[-1]
    M = nx_c.numel() // D
    dx = torch.empty_like(nx_c)

    block_d = triton.next_power_of_2(D)
    num_sms = _get_num_sms(nx_c.device)
    grid_size = min(M, 4 * num_sms)
    dw_partial = torch.empty((grid_size, D), device=nx_c.device, dtype=torch.float32)
    num_warps = 4 if block_d <= 1024 else 8
    _add_rms_norm_bwd_kernel[(grid_size,)](
      nx_c,
      w_c,
      rstd,
      do_c,
      dnx_c,
      dx,
      dw_partial,
      M,
      D=D,
      BLOCK_D=block_d,
      HAS_DNEWX=has_dnewx,
      num_warps=num_warps,
    )
    dw = dw_partial.sum(dim=0).to(dtype=weight.dtype)
    return dx, dw

  @_add_rms_norm_bwd_op.register_fake
  def _add_rms_norm_bwd_fake(
    new_x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dout: torch.Tensor,
    dnew_x: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return (
      torch.empty_like(new_x),
      torch.empty_like(weight),
    )

  def _setup_ctx_add_rms(ctx, inputs, output):
    x, residual, weight, _eps, _out_bf16 = inputs
    _out, new_x, rstd = output
    ctx.save_for_backward(new_x, weight, rstd)
    ctx.x_dtype = x.dtype
    ctx.r_dtype = residual.dtype

  def _bwd_add_rms(ctx, dout, dnew_x, _drstd):
    new_x, weight, rstd = ctx.saved_tensors
    if dout is None:
      dout = torch.zeros_like(new_x)
    dx, dw = _add_rms_norm_bwd_op(new_x, weight, rstd, dout, dnew_x)
    # new_x = x + residual => d_x == d_residual == dx (zero-copy when dtypes match).
    dx_x = dx if dx.dtype == ctx.x_dtype else dx.to(dtype=ctx.x_dtype)
    dx_r = dx if dx.dtype == ctx.r_dtype else dx.to(dtype=ctx.r_dtype)
    return dx_x, dx_r, dw, None, None

  _add_rms_norm_fwd_op.register_autograd(_bwd_add_rms, setup_context=_setup_ctx_add_rms)

  # ---- A3a: Fused Add + RMSNorm + Interleaved RoPE custom_op ----
  @torch.library.custom_op("scalebfm::add_rmsnorm_rope_fwd", mutates_args=())
  def _add_rmsnorm_rope_fwd_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    out_dtype_bf16: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    r_c = residual.contiguous()
    w_c = weight.contiguous()
    B, S, D = x_c.shape
    half_d = D // 2
    cos_c = cos.reshape(-1, half_d)[:S].contiguous()
    sin_c = sin.reshape(-1, half_d)[:S].contiguous()
    M = B * S
    new_x_dtype = torch.promote_types(x_c.dtype, r_c.dtype)
    out_dtype = torch.bfloat16 if out_dtype_bf16 else new_x_dtype
    out_norm = torch.empty((B, S, D), device=x_c.device, dtype=out_dtype)
    out_rope = torch.empty((B, S, D), device=x_c.device, dtype=out_dtype)
    new_x = torch.empty((B, S, D), device=x_c.device, dtype=new_x_dtype)
    rstd = torch.empty((M,), device=x_c.device, dtype=torch.float32)

    block_d = triton.next_power_of_2(D)
    block_half_d = block_d // 2
    num_sms = _get_num_sms(x_c.device)
    grid_size = min(M, 4 * num_sms)
    num_warps = 4 if block_d <= 1024 else 8
    _add_rmsnorm_rope_fwd_kernel[(grid_size,)](
      x_c,
      r_c,
      w_c,
      cos_c,
      sin_c,
      out_norm,
      out_rope,
      new_x,
      rstd,
      M,
      S=S,
      D=D,
      HALF_D=half_d,
      BLOCK_D=block_d,
      BLOCK_HALF_D=block_half_d,
      eps=eps,
      num_warps=num_warps,
    )
    return out_norm, out_rope, new_x, rstd

  @_add_rmsnorm_rope_fwd_op.register_fake
  def _add_rmsnorm_rope_fwd_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    out_dtype_bf16: bool = False,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, S, D = x.shape
    new_x_dtype = torch.promote_types(x.dtype, residual.dtype)
    out_dtype = torch.bfloat16 if out_dtype_bf16 else new_x_dtype
    return (
      torch.empty((B, S, D), device=x.device, dtype=out_dtype),
      torch.empty((B, S, D), device=x.device, dtype=out_dtype),
      torch.empty((B, S, D), device=x.device, dtype=new_x_dtype),
      torch.empty((B * S,), device=x.device, dtype=torch.float32),
    )

  @torch.library.custom_op("scalebfm::add_rmsnorm_rope_bwd", mutates_args=())
  def _add_rmsnorm_rope_bwd_op(
    new_x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dout_norm: torch.Tensor | None,
    dout_rope: torch.Tensor | None,
    dnew_x: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    nx_c = new_x.contiguous()
    w_c = weight.contiguous()
    B, S, D = nx_c.shape
    half_d = D // 2
    cos_c = cos.reshape(-1, half_d)[:S].contiguous()
    sin_c = sin.reshape(-1, half_d)[:S].contiguous()
    has_dnorm = dout_norm is not None
    has_drope = dout_rope is not None
    has_dnewx = dnew_x is not None
    dn_c = dout_norm.contiguous() if dout_norm is not None else nx_c
    dr_c = dout_rope.contiguous() if dout_rope is not None else nx_c
    dnx_c = dnew_x.contiguous() if dnew_x is not None else nx_c

    M = B * S
    dx = torch.empty_like(nx_c)
    block_d = triton.next_power_of_2(D)
    block_half_d = block_d // 2
    num_sms = _get_num_sms(nx_c.device)
    grid_size = min(M, 4 * num_sms)
    dw_partial = torch.empty((grid_size, D), device=nx_c.device, dtype=torch.float32)
    num_warps = 4 if block_d <= 1024 else 8
    _add_rmsnorm_rope_bwd_kernel[(grid_size,)](
      nx_c,
      w_c,
      rstd,
      cos_c,
      sin_c,
      dn_c,
      dr_c,
      dnx_c,
      dx,
      dw_partial,
      M,
      S=S,
      D=D,
      HALF_D=half_d,
      BLOCK_D=block_d,
      BLOCK_HALF_D=block_half_d,
      HAS_DNORM=has_dnorm,
      HAS_DROPE=has_drope,
      HAS_DNEWX=has_dnewx,
      num_warps=num_warps,
    )
    dw = dw_partial.sum(dim=0).to(dtype=weight.dtype)
    return dx, dw

  @_add_rmsnorm_rope_bwd_op.register_fake
  def _add_rmsnorm_rope_bwd_fake(
    new_x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dout_norm: torch.Tensor | None,
    dout_rope: torch.Tensor | None,
    dnew_x: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    return (
      torch.empty_like(new_x),
      torch.empty_like(weight),
    )

  def _setup_ctx_add_rms_rope(ctx, inputs, output):
    x, residual, weight, cos, sin, _eps, _out_bf16 = inputs
    _out_norm, _out_rope, new_x, rstd = output
    ctx.save_for_backward(new_x, weight, rstd, cos, sin)
    ctx.x_dtype = x.dtype
    ctx.r_dtype = residual.dtype

  def _bwd_add_rms_rope(ctx, dout_norm, dout_rope, dnew_x, _drstd):
    new_x, weight, rstd, cos, sin = ctx.saved_tensors
    dx, dw = _add_rmsnorm_rope_bwd_op(
      new_x, weight, rstd, cos, sin, dout_norm, dout_rope, dnew_x
    )
    dx_x = dx if dx.dtype == ctx.x_dtype else dx.to(dtype=ctx.x_dtype)
    dx_r = dx if dx.dtype == ctx.r_dtype else dx.to(dtype=ctx.r_dtype)
    return dx_x, dx_r, dw, None, None, None, None

  _add_rmsnorm_rope_fwd_op.register_autograd(
    _bwd_add_rms_rope, setup_context=_setup_ctx_add_rms_rope
  )


def fused_add_rms_norm(
  x: torch.Tensor,
  residual: torch.Tensor,
  weight: torch.Tensor,
  eps: float = 1e-8,
  *,
  out_dtype_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Compute ``(rms_norm(x + residual, weight, eps), x + residual)`` in one kernel."""
  if can_use_triton_add_rms_norm(x, residual, weight):
    out, new_x, _ = _add_rms_norm_fwd_op(x, residual, weight, eps, out_dtype_bf16)
    return out, new_x
  new_x = x + residual
  out = F.rms_norm(new_x, (new_x.shape[-1],), weight.to(new_x.dtype), eps)
  if out_dtype_bf16:
    out = out.to(torch.bfloat16)
  return out, new_x


def fused_add_rmsnorm_rope(
  x: torch.Tensor,
  residual: torch.Tensor,
  weight: torch.Tensor,
  cos: torch.Tensor,
  sin: torch.Tensor,
  eps: float = 1e-8,
  *,
  out_dtype_bf16: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Compute ``(x_norm, rope(x_norm), x + residual)`` in one persistent Triton kernel."""
  if can_use_triton_add_rmsnorm_rope(x, residual, weight, cos, sin):
    out_norm, out_rope, new_x, _ = _add_rmsnorm_rope_fwd_op(
      x, residual, weight, cos, sin, eps, out_dtype_bf16
    )
    return out_norm, out_rope, new_x
  new_x = x + residual
  x_norm = F.rms_norm(new_x, (new_x.shape[-1],), weight.to(new_x.dtype), eps)
  if out_dtype_bf16:
    x_norm = x_norm.to(torch.bfloat16)
  seq_len = x_norm.shape[1]
  cos_s = cos[:, :seq_len, :].to(dtype=x_norm.dtype)
  sin_s = sin[:, :seq_len, :].to(dtype=x_norm.dtype)
  x_even = x_norm[..., 0::2]
  x_odd = x_norm[..., 1::2]
  out_even = x_even * cos_s - x_odd * sin_s
  out_odd = x_even * sin_s + x_odd * cos_s
  x_rope = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
  return x_norm, x_rope, new_x
