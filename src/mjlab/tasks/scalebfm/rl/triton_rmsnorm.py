"""Zero-atomic persistent Triton Fused Add+RMSNorm for ScaleBFM (L6).

Architecture highlights:
  - Fuses ``new_x = x + residual`` and ``out = rms_norm(new_x, weight, eps)`` into
    a single HBM pass (eliminating intermediate residual write+read traffic).
  - Persistent CTA grid sized to ``min(num_rows, 2 * num_SMs)`` (376 CTAs on RTX
    PRO 6000 Blackwell's 188 SMs; auto-adapts to T4/L4/A100).
  - Zero-atomic deterministic backward: each CTA accumulates ``d_weight`` in FP32
    registers across its assigned rows and writes one row into ``dw_partial``,
    followed by deterministic FP32 reduction — zero ``tl.atomic_add`` contention,
    FP32 master ``weight`` preserved, and single ``dx`` write shared by ``x`` and
    ``residual``!
  - Registered via ``torch.library.custom_op`` for zero-graph-break ``torch.compile``
    with lazy Triton import + exact PyTorch fallback on CPU / non-Triton.
"""

from __future__ import annotations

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

  @torch.library.custom_op("scalebfm::add_rms_norm_fwd", mutates_args=())
  def _add_rms_norm_fwd_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    r_c = residual.contiguous()
    w_c = weight.contiguous()
    orig_shape = x_c.shape
    D = orig_shape[-1]
    M = x_c.numel() // D
    out_dtype = torch.promote_types(x_c.dtype, r_c.dtype)
    out = torch.empty(orig_shape, device=x_c.device, dtype=out_dtype)
    new_x = torch.empty(orig_shape, device=x_c.device, dtype=out_dtype)
    rstd = torch.empty((M,), device=x_c.device, dtype=torch.float32)

    block_d = triton.next_power_of_2(D)
    num_sms = _get_num_sms(x_c.device)
    grid_size = min(M, 2 * num_sms)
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
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    M = x.numel() // D
    out_dtype = torch.promote_types(x.dtype, residual.dtype)
    return (
      torch.empty(x.shape, device=x.device, dtype=out_dtype),
      torch.empty(x.shape, device=x.device, dtype=out_dtype),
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
    dnx_c = dnew_x.contiguous() if has_dnewx else do_c

    D = nx_c.shape[-1]
    M = nx_c.numel() // D
    dx = torch.empty_like(nx_c)

    block_d = triton.next_power_of_2(D)
    num_sms = _get_num_sms(nx_c.device)
    grid_size = min(M, 2 * num_sms)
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
    x, residual, weight, _eps = inputs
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
    return dx_x, dx_r, dw, None

  _add_rms_norm_fwd_op.register_autograd(_bwd_add_rms, setup_context=_setup_ctx_add_rms)


def fused_add_rms_norm(
  x: torch.Tensor,
  residual: torch.Tensor,
  weight: torch.Tensor,
  eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Compute ``(rms_norm(x + residual, weight, eps), x + residual)`` in one kernel."""
  if can_use_triton_add_rms_norm(x, residual, weight):
    out, new_x, _ = _add_rms_norm_fwd_op(x, residual, weight, eps)
    return out, new_x
  new_x = x + residual
  out = F.rms_norm(new_x, (new_x.shape[-1],), weight.to(new_x.dtype), eps)
  return out, new_x
