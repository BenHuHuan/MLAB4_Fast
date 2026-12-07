"""Dual-LR Zero-Sync PPO for ScaleBFM HumanoidTransformer (A1 + A3c + A3d + C1-Strict DDP).

Supports BF16-first lossless precision contracts (``bf16`` default on ``sm_80+``
with automatic ``sm_75 -> fp16`` + min-scale ``GradScaler`` and CPU ``fp32`` fallback), ``max-autotune-no-cudagraphs`` on ``sm_80+`` (A1),
packed BF16 ``DictRolloutStorage`` with pre-masked ``policy_task`` & scalar ``old_sigma`` (A3c),
compiled pure-FP32 analytical PPO loss/KL (A3d), bucketed BF16 ``DistributedDataParallel``
with global advantage normalization (C1-Strict), native fused Adam ``found_inf`` fail-closed
NaN guards, exact GPU float64 KL-LR, and compatible Adam checkpoint export/restore.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch
import torch.distributed as _torch_dist
import torch.nn as nn
import torch.optim as optim
from torch.amp.grad_scaler import GradScaler
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_hooks
from torch.nn.parallel import DistributedDataParallel as DDP

from mjlab.rl.zero_sync_ppo import (
  export_compatible_adam_state_dict,
  restore_adam_state_dict_preserving_fused,
)
from mjlab.tasks.scalebfm.rl.actor_critic_bfm import ActorCriticHumanoidTransformer

dist: Any = _torch_dist
PrecisionMode = Literal["fp32", "tf32", "fp16", "bf16"]

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_HALF_LOG_2PI_E = 0.5 + _LOG_SQRT_2PI


def resolve_precision_mode(
  precision: str,
  device: torch.device,
  *,
  use_bf16: bool | None = None,
) -> PrecisionMode:
  """Resolve effective precision mode with automatic hardware compatibility fallback."""
  req = str(precision).lower()
  if use_bf16 is True and req == "fp32":
    req = "bf16"
  if req not in ("fp32", "tf32", "fp16", "bf16"):
    raise ValueError(
      f"Invalid precision={precision!r}; expected one of ('fp32', 'tf32', 'fp16', 'bf16')"
    )
  if device.type != "cuda" or not torch.cuda.is_available():
    return "fp32"
  if req == "bf16":
    major, _minor = torch.cuda.get_device_capability(device)
    bf16_ok = major >= 8 and bool(torch.cuda.is_bf16_supported())
    if not bf16_ok:
      print(
        f"[WARN] ZeroSyncBfmPPO: requested precision='bf16' on sm_{major}{_minor} "
        "(no native BF16 Tensor Cores); falling back to precision='fp16' + GradScaler.",
        flush=True,
      )
      return "fp16"
  return req  # type: ignore[return-value]


def resolve_compile_mode(compile_mode: str, device: torch.device) -> str:
  """Resolve torch.compile mode: max-autotune-no-cudagraphs on sm_80+, default on sm_75."""
  req = str(compile_mode).lower()
  if req != "auto":
    return req
  if device.type != "cuda" or not torch.cuda.is_available():
    return "default"
  major, _minor = torch.cuda.get_device_capability(device)
  return "max-autotune-no-cudagraphs" if major >= 8 else "default"


@contextmanager
def _tf32_scope(precision: PrecisionMode, device: torch.device) -> Iterator[None]:
  """Scope CUDA TF32 flags once around a rollout/update block (zero global leaks)."""
  if device.type != "cuda" or precision not in ("fp32", "tf32"):
    yield
    return
  prev_tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32)
  prev_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
  prev_prec = torch.get_float32_matmul_precision()
  try:
    if precision == "fp32":
      torch.backends.cuda.matmul.allow_tf32 = False
      torch.backends.cudnn.allow_tf32 = False
      torch.set_float32_matmul_precision("highest")
    else:
      torch.backends.cuda.matmul.allow_tf32 = True
      torch.backends.cudnn.allow_tf32 = True
      torch.set_float32_matmul_precision("high")
    yield
  finally:
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
    torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
    torch.set_float32_matmul_precision(prev_prec)


def _amp_autocast(precision: PrecisionMode, device: torch.device):
  if device.type == "cuda" and precision == "fp16":
    return torch.autocast("cuda", dtype=torch.float16, enabled=True)
  if device.type == "cuda" and precision == "bf16":
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=True)
  return torch.autocast("cuda", enabled=False)


@contextmanager
def _precision_context(
  precision: PrecisionMode, device: torch.device
) -> Iterator[None]:
  """Scoped precision & matmul TF32 guard (zero leaked global side effects!)."""
  if device.type != "cuda":
    yield
    return
  if precision in ("fp32", "tf32"):
    with _tf32_scope(precision, device):
      yield
  else:
    with _amp_autocast(precision, device):
      yield


def analytical_ppo_actor_loss(
  mean: torch.Tensor,
  std: torch.Tensor,
  actions: torch.Tensor,
  adv: torch.Tensor,
  old_logp: torch.Tensor,
  old_mu: torch.Tensor,
  old_sigma: torch.Tensor,
  clip_param: float,
  entropy_coef: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """A3d: Pure-FP32 analytical Normal log_prob, entropy, Gaussian KL, and PPO surrogate."""
  mean_f = mean.float()
  std_f = std.float()
  act_f = actions.float()
  inv_std = std_f.reciprocal()
  z = (act_f - mean_f) * inv_std
  log_std = torch.log(std_f)
  actions_logp = (-0.5 * (z * z) - log_std - _LOG_SQRT_2PI).sum(dim=-1)
  ent_mean = (log_std + _HALF_LOG_2PI_E).sum(dim=-1).mean()

  with torch.no_grad():
    var = std_f * std_f
    old_var = old_sigma * old_sigma
    diff = old_mu - mean_f
    kl = torch.sum(
      torch.log(std_f / (old_sigma + 1e-8) + 1e-8)
      + (old_var + diff * diff) / (2.0 * var + 1e-8)
      - 0.5,
      dim=-1,
    )
    kl_mean = torch.mean(kl)

  ratio = torch.exp(actions_logp - torch.squeeze(old_logp, -1))
  adv_1d = torch.squeeze(adv, -1)
  surr = -adv_1d * ratio
  surr_clipped = -adv_1d * torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param)
  surrogate_loss = torch.max(surr, surr_clipped).mean()
  actor_loss = surrogate_loss - entropy_coef * ent_mean
  return actor_loss, surrogate_loss, ent_mean, kl_mean


class _ActorDdpBranch(nn.Module):
  """Thin DDP wrapper owning ONLY Actor params (no Critic submodule leakage!)."""

  def __init__(self, policy: ActorCriticHumanoidTransformer):
    super().__init__()
    # Keep non-Module reference via object.__setattr__ so nn.Module does NOT register Critic params!
    object.__setattr__(self, "_policy_ref", policy)
    self.actor = policy.actor
    self.actor_task_embedder = policy.actor_task_embedder
    if not policy.state_dependent_std:
      if policy.noise_std_type == "scalar":
        self.std = policy.std
      else:
        self.log_std = policy.log_std

  def forward(
    self, obs_mb: dict[str, torch.Tensor]
  ) -> tuple[torch.Tensor, torch.Tensor]:
    policy: ActorCriticHumanoidTransformer = object.__getattribute__(
      self, "_policy_ref"
    )
    return policy.compute_action_dist_params(obs_mb)


class _CriticDdpBranch(nn.Module):
  """Thin DDP wrapper owning ONLY Critic params (no Actor submodule leakage!)."""

  def __init__(self, policy: ActorCriticHumanoidTransformer):
    super().__init__()
    object.__setattr__(self, "_policy_ref", policy)
    self.critic = policy.critic
    self.critic_task_embedder = policy.critic_task_embedder

  def forward(self, obs_mb: dict[str, torch.Tensor]) -> torch.Tensor:
    policy: ActorCriticHumanoidTransformer = object.__getattribute__(
      self, "_policy_ref"
    )
    return policy.evaluate(obs_mb)


class DictRolloutStorage:
  """GPU-resident dict-observation rollout storage with A3c packed BF16 & pre-masked task obs."""

  def __init__(
    self,
    num_envs: int,
    num_transitions_per_env: int,
    obs_example: dict[str, torch.Tensor],
    num_actions: int,
    device: torch.device | str,
    *,
    obs_dtype: torch.dtype | None = None,
    pre_mask_policy_task: bool = False,
    scalar_sigma: bool = False,
  ):
    self.num_envs = num_envs
    self.num_transitions_per_env = num_transitions_per_env
    self.device = torch.device(device)
    self.step = 0
    self.pre_mask_policy_task = bool(
      pre_mask_policy_task
      and "policy_task" in obs_example
      and "mode_mapping" in obs_example
    )
    self.scalar_sigma = bool(scalar_sigma)

    stored_items = [
      (k, v)
      for k, v in obs_example.items()
      if not (self.pre_mask_policy_task and k == "mode_mapping")
    ]
    # Pack homogeneous-dtype obs into ONE contiguous flat tensor for single-kernel gather (A3c).
    self._obs_dtype: torch.dtype | None = obs_dtype
    can_pack = len(stored_items) > 0 and (
      obs_dtype is not None or len({v.dtype for _, v in stored_items}) == 1
    )
    self._packed_obs: torch.Tensor | None = None
    self._obs_layout: list[tuple[str, int, int, tuple[int, ...]]] = []
    self._total_obs_elems = 0
    self.obs: dict[str, torch.Tensor] = {}

    if can_pack:
      pack_dtype = obs_dtype if obs_dtype is not None else stored_items[0][1].dtype
      offset = 0
      for k, v in stored_items:
        feat_shape = tuple(v.shape[1:])
        n_elems = 1
        for dim in feat_shape:
          n_elems *= int(dim)
        self._obs_layout.append((k, offset, offset + n_elems, feat_shape))
        offset += n_elems
      self._total_obs_elems = offset
      self._packed_obs = torch.zeros(
        (num_transitions_per_env, num_envs, offset),
        dtype=pack_dtype,
        device=self.device,
      )
      for k, start, end, feat_shape in self._obs_layout:
        self.obs[k] = self._packed_obs[..., start:end].view(
          num_transitions_per_env, num_envs, *feat_shape
        )
    else:
      self.obs = {
        k: torch.zeros(
          (num_transitions_per_env, num_envs, *v.shape[1:]),
          dtype=obs_dtype if obs_dtype is not None else v.dtype,
          device=self.device,
        )
        for k, v in stored_items
      }

    self.actions = torch.zeros(
      num_transitions_per_env, num_envs, num_actions, device=self.device
    )
    self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
    self.dones = torch.zeros(
      num_transitions_per_env, num_envs, 1, dtype=torch.uint8, device=self.device
    )
    self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
    self.actions_log_prob = torch.zeros(
      num_transitions_per_env, num_envs, 1, device=self.device
    )
    self.mu = torch.zeros(
      num_transitions_per_env, num_envs, num_actions, device=self.device
    )
    if self.scalar_sigma:
      self.sigma = torch.zeros(1, num_actions, device=self.device)
    else:
      self.sigma = torch.zeros(
        num_transitions_per_env, num_envs, num_actions, device=self.device
      )
    self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
    self.advantages = torch.zeros(
      num_transitions_per_env, num_envs, 1, device=self.device
    )

  def stage_obs(self, obs: dict[str, torch.Tensor]) -> None:
    """Copy pre-step obs into current slot BEFORE EnvFullStepGraph mutates obs in-place."""
    if self.step >= self.num_transitions_per_env:
      raise OverflowError("Rollout storage overflow")
    s = self.step
    for k, buf in self.obs.items():
      src = obs[k]
      if self.pre_mask_policy_task and k == "policy_task" and "mode_mapping" in obs:
        mm = obs["mode_mapping"]
        if mm.dim() == 2 and src.dim() == 3:
          mm = mm.unsqueeze(-2)
        src = src * mm
      buf[s].copy_(src)

  def commit_transition(
    self,
    actions: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    actions_log_prob: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
  ) -> None:
    """Commit step transition tensors after ``stage_obs`` and ``env.step``."""
    s = self.step
    self.actions[s].copy_(actions)
    self.rewards[s].copy_(rewards.view(-1, 1))
    self.dones[s].copy_(dones.view(-1, 1))
    self.values[s].copy_(values.view(-1, 1))
    self.actions_log_prob[s].copy_(actions_log_prob.view(-1, 1))
    self.mu[s].copy_(mu)
    if self.scalar_sigma:
      self.sigma.copy_(sigma[0:1])
    else:
      self.sigma[s].copy_(sigma)
    self.step += 1

  def add_transitions(
    self,
    obs: dict[str, torch.Tensor],
    actions: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    values: torch.Tensor,
    actions_log_prob: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
  ) -> None:
    self.stage_obs(obs)
    self.commit_transition(actions, rewards, dones, values, actions_log_prob, mu, sigma)

  def clear(self) -> None:
    self.step = 0

  @torch.no_grad()
  def compute_returns(
    self, last_values: torch.Tensor, gamma: float, lam: float
  ) -> None:
    advantage = torch.zeros_like(self.values[0])
    for step in reversed(range(self.num_transitions_per_env)):
      next_values = (
        last_values
        if step == self.num_transitions_per_env - 1
        else self.values[step + 1]
      )
      next_is_not_terminal = 1.0 - self.dones[step].float()
      delta = (
        self.rewards[step]
        + next_is_not_terminal * gamma * next_values
        - self.values[step]
      )
      advantage = delta + next_is_not_terminal * gamma * lam * advantage
      self.returns[step] = advantage + self.values[step]
    self.advantages = self.returns - self.values
    # Isolate rare non-finite transition(s) so 1 bad value cannot poison all 524k advantages
    # via mean()/std(), while still failing closed if EVERY transition is non-finite.
    # Under multi-GPU DDP (C1-Strict), synchronize global mean/std across all ranks!
    finite_mask = torch.isfinite(self.advantages)
    valid_count = finite_mask.sum().to(dtype=torch.float64)
    safe_adv = torch.where(
      finite_mask, self.advantages, torch.zeros_like(self.advantages)
    )
    adv_sum = safe_adv.sum(dtype=torch.float64)
    use_dist = bool(
      dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    )
    if use_dist:
      stats_vec = torch.stack((adv_sum, valid_count))
      dist.all_reduce(stats_vec, op=dist.ReduceOp.SUM)
      adv_sum = stats_vec[0]
      valid_count = stats_vec[1]

    has_any_valid = valid_count > 0.0
    adv_mean = (adv_sum / valid_count.clamp_min(1.0)).to(dtype=self.advantages.dtype)
    sq_diff_sum = torch.where(
      finite_mask,
      (self.advantages - adv_mean).pow(2),
      torch.zeros_like(self.advantages),
    ).sum(dtype=torch.float64)
    if use_dist:
      dist.all_reduce(sq_diff_sum, op=dist.ReduceOp.SUM)
    adv_var = (sq_diff_sum / (valid_count - 1.0).clamp_min(1.0)).to(
      dtype=self.advantages.dtype
    )
    norm_adv = torch.where(
      finite_mask,
      (self.advantages - adv_mean) / (torch.sqrt(adv_var) + 1e-8),
      torch.zeros_like(self.advantages),
    )
    self.advantages = torch.where(has_any_valid, norm_adv, self.advantages)

  def mini_batch_generator(
    self, num_mini_batches: int, num_epochs: int
  ) -> Iterator[tuple]:
    batch_size = self.num_envs * self.num_transitions_per_env
    mini_batch_size = batch_size // num_mini_batches
    flat_packed = (
      self._packed_obs.reshape(batch_size, self._total_obs_elems)
      if self._packed_obs is not None
      else None
    )
    flat_obs = (
      None
      if flat_packed is not None
      else {k: v.flatten(0, 1) for k, v in self.obs.items()}
    )
    flat_actions = self.actions.flatten(0, 1)
    flat_values = self.values.flatten(0, 1)
    flat_returns = self.returns.flatten(0, 1)
    flat_old_logp = self.actions_log_prob.flatten(0, 1)
    flat_adv = self.advantages.flatten(0, 1)
    flat_mu = self.mu.flatten(0, 1)
    flat_sigma = None if self.scalar_sigma else self.sigma.flatten(0, 1)

    for _ in range(num_epochs):
      indices = torch.randperm(batch_size, device=self.device)
      for i in range(num_mini_batches):
        idx = indices[i * mini_batch_size : (i + 1) * mini_batch_size]
        if flat_packed is not None:
          mb_packed = torch.index_select(flat_packed, 0, idx)
          obs_mb = {
            k: mb_packed[:, start:end].view(mini_batch_size, *feat_shape)
            for k, start, end, feat_shape in self._obs_layout
          }
        else:
          assert flat_obs is not None
          obs_mb = {k: v[idx] for k, v in flat_obs.items()}
        sigma_mb = self.sigma if flat_sigma is None else flat_sigma[idx]
        yield (
          obs_mb,
          flat_actions[idx],
          flat_values[idx],
          flat_adv[idx],
          flat_returns[idx],
          flat_old_logp[idx],
          flat_mu[idx],
          sigma_mb,
        )


@dataclass
class ZeroSyncBfmPpoCfg:
  value_loss_coef: float = 1.0
  use_clipped_value_loss: bool = True
  clip_param: float = 0.2
  entropy_coef: float = 0.005
  num_learning_epochs: int = 2
  num_mini_batches: int = 32
  actor_learning_rate: float = 2.0e-5
  critic_learning_rate: float = 1.0e-3
  schedule: str = "adaptive"
  gamma: float = 0.99
  lam: float = 0.95
  desired_kl: float = 0.01
  max_grad_norm: float = 1.0
  # Strict IEEE FP32 default matching MLAB4_Fast; opt into tf32 / fp16 / bf16 explicitly.
  precision: PrecisionMode = "bf16"
  # Deprecated backwards-compatibility flag (None -> follow precision).
  use_bf16: bool | None = None
  use_compile: bool = True
  compile_mode: str = "auto"
  # A1: Default False (saves 2-3 GiB VRAM, simplifies DDP; B=8192 already saturates 188 SMs).
  use_dual_stream: bool = False
  # A3c: Packed BF16 storage (gated on precision == "bf16") + pre-masked policy_task + scalar sigma.
  use_packed_storage: bool = True
  min_actor_lr: float = 1e-6
  max_actor_lr: float = 1e-3
  min_critic_lr: float = 1e-5
  max_critic_lr: float = 1e-3
  critic_weight_decay: float = 0.0


class ZeroSyncBfmPPO:
  """Zero-Sync Dual-Optimizer PPO for HumanoidTransformer (A1 + A3c + A3d + C1-Strict DDP)."""

  def __init__(
    self,
    policy: ActorCriticHumanoidTransformer,
    cfg: ZeroSyncBfmPpoCfg,
    device: torch.device | str,
  ):
    self.policy = policy.to(device)
    self.cfg = cfg
    self.device = torch.device(device)
    self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
    self.precision: PrecisionMode = resolve_precision_mode(
      cfg.precision, self.device, use_bf16=cfg.use_bf16
    )

    self.is_distributed = bool(dist.is_available() and dist.is_initialized())
    self.world_size = int(dist.get_world_size()) if self.is_distributed else 1
    self.rank = int(dist.get_rank()) if self.is_distributed else 0
    if self.is_distributed and self.world_size > 1:
      for p in self.policy.parameters():
        dist.broadcast(p.data, src=0)

    self.actor_lr = float(cfg.actor_learning_rate)
    self.critic_lr = float(cfg.critic_learning_rate)
    self.compile_mode = resolve_compile_mode(cfg.compile_mode, self.device)

    if cfg.use_compile and self.is_cuda:
      self.policy.actor = cast(
        Any, torch.compile(self.policy.actor, mode=self.compile_mode)
      )
      self.policy.critic = cast(
        Any, torch.compile(self.policy.critic, mode=self.compile_mode)
      )
      self.policy.actor_task_embedder = cast(
        Any, torch.compile(self.policy.actor_task_embedder, mode=self.compile_mode)
      )
      self.policy.critic_task_embedder = cast(
        Any, torch.compile(self.policy.critic_task_embedder, mode=self.compile_mode)
      )
      self._ppo_actor_loss_fn = cast(
        Any, torch.compile(analytical_ppo_actor_loss, mode="default")
      )
    else:
      self._ppo_actor_loss_fn = analytical_ppo_actor_loss

    # C1-Strict: Bucketed DDP with overlapped backward AllReduce (+ bf16_compress_hook in bf16).
    self._actor_ddp: DDP | None = None
    self._critic_ddp: DDP | None = None
    if self.is_distributed and self.world_size > 1:
      dev_ids = (
        [
          self.device.index
          if self.device.index is not None
          else torch.cuda.current_device()
        ]
        if self.is_cuda
        else None
      )
      actor_branch = _ActorDdpBranch(self.policy)
      critic_branch = _CriticDdpBranch(self.policy)
      self._actor_ddp = DDP(
        actor_branch,
        device_ids=dev_ids,
        gradient_as_bucket_view=True,
        static_graph=True,
      )
      self._critic_ddp = DDP(
        critic_branch,
        device_ids=dev_ids,
        gradient_as_bucket_view=True,
        static_graph=True,
      )
      if self.is_cuda and self.precision == "bf16":
        self._actor_ddp.register_comm_hook(
          state=None, hook=ddp_hooks.bf16_compress_hook
        )
        self._critic_ddp.register_comm_hook(
          state=None, hook=ddp_hooks.bf16_compress_hook
        )

    # Cache parameter lists once (zero per-minibatch list allocations).
    self._actor_params: list[nn.Parameter] = self.policy.actor_parameters
    self._critic_params: list[nn.Parameter] = self.policy.critic_parameters

    self._actor_lr_fp64: torch.Tensor | None = None
    self._critic_lr_fp64: torch.Tensor | None = None
    self._actor_lr_gpu: torch.Tensor | None = None
    self._critic_lr_gpu: torch.Tensor | None = None

    critic_wd = float(cfg.critic_weight_decay)
    if self.is_cuda:
      self._actor_lr_fp64 = torch.tensor(
        self.actor_lr, device=self.device, dtype=torch.float64
      )
      self._critic_lr_fp64 = torch.tensor(
        self.critic_lr, device=self.device, dtype=torch.float64
      )
      self._actor_lr_gpu = torch.tensor(
        self.actor_lr, device=self.device, dtype=torch.float32
      )
      self._critic_lr_gpu = torch.tensor(
        self.critic_lr, device=self.device, dtype=torch.float32
      )
      self.actor_optimizer = optim.Adam(
        self._actor_params, lr=self._actor_lr_gpu, fused=True
      )
      if critic_wd > 0.0:
        self.critic_optimizer: optim.Optimizer = optim.AdamW(
          self._critic_params,
          lr=self._critic_lr_gpu,
          weight_decay=critic_wd,
          fused=True,
        )
      else:
        self.critic_optimizer = optim.Adam(
          self._critic_params, lr=self._critic_lr_gpu, fused=True
        )
      if self.precision != "fp16":
        # Native fused Adam/AdamW fail-closed GPU NaN guard (zero CPU sync!).
        self.actor_optimizer.found_inf = torch.zeros(  # type: ignore[attr-defined]
          (), device=self.device, dtype=torch.float32
        )
        self.critic_optimizer.found_inf = torch.zeros(  # type: ignore[attr-defined]
          (), device=self.device, dtype=torch.float32
        )
    else:
      self.actor_optimizer = optim.Adam(
        self._actor_params, lr=self.actor_lr, fused=False
      )
      if critic_wd > 0.0:
        self.critic_optimizer = optim.AdamW(
          self._critic_params,
          lr=self.critic_lr,
          weight_decay=critic_wd,
          fused=False,
        )
      else:
        self.critic_optimizer = optim.Adam(
          self._critic_params, lr=self.critic_lr, fused=False
        )

    # Separate zero-sync GradScalers for fp16 (independent streams for L5!).
    use_scaler = self.is_cuda and self.precision == "fp16"
    self.actor_scaler = GradScaler("cuda", enabled=use_scaler)
    self.critic_scaler = GradScaler("cuda", enabled=use_scaler)

    # Optional dual-stream Actor/Critic overlap (disabled by default & under DDP).
    self.use_dual_stream = bool(
      cfg.use_dual_stream and self.is_cuda and self.world_size == 1
    )
    self._critic_stream: torch.cuda.Stream | None = (
      torch.cuda.Stream(device=self.device) if self.use_dual_stream else None
    )
    self.storage: DictRolloutStorage | None = None

  def init_storage(
    self,
    num_envs: int,
    num_steps_per_env: int,
    obs_example: dict[str, torch.Tensor],
    num_actions: int,
  ) -> None:
    # A3c: BF16 packed obs strictly gated on precision == "bf16" (bit-identical to autocast cast).
    use_packed = bool(self.cfg.use_packed_storage)
    obs_dtype = torch.bfloat16 if (use_packed and self.precision == "bf16") else None
    pre_mask = bool(use_packed and self.policy.has_mode)
    scalar_sigma = bool(use_packed and not self.policy.state_dependent_std)
    self.storage = DictRolloutStorage(
      num_envs,
      num_steps_per_env,
      obs_example,
      num_actions,
      self.device,
      obs_dtype=obs_dtype,
      pre_mask_policy_task=pre_mask,
      scalar_sigma=scalar_sigma,
    )

  def _sync_lr_tensors(self) -> None:
    if self._actor_lr_fp64 is not None and self._actor_lr_gpu is not None:
      self._actor_lr_fp64.fill_(float(self.actor_lr))
      self._actor_lr_gpu.copy_(self._actor_lr_fp64.to(torch.float32))
      for g in self.actor_optimizer.param_groups:
        g["lr"] = self._actor_lr_gpu
    else:
      for g in self.actor_optimizer.param_groups:
        g["lr"] = float(self.actor_lr)
    if self._critic_lr_fp64 is not None and self._critic_lr_gpu is not None:
      self._critic_lr_fp64.fill_(float(self.critic_lr))
      self._critic_lr_gpu.copy_(self._critic_lr_fp64.to(torch.float32))
      for g in self.critic_optimizer.param_groups:
        g["lr"] = self._critic_lr_gpu
    else:
      for g in self.critic_optimizer.param_groups:
        g["lr"] = float(self.critic_lr)

  def export_optimizer_state_dicts(self) -> tuple[dict[str, Any], dict[str, Any]]:
    """Export CPU- & standard-Adam-compatible optimizer checkpoints."""
    return (
      export_compatible_adam_state_dict(self.actor_optimizer),
      export_compatible_adam_state_dict(self.critic_optimizer),
    )

  def load_optimizer_state_dicts(
    self,
    actor_sd: dict[str, Any],
    critic_sd: dict[str, Any],
    *,
    actor_lr: float | None = None,
    critic_lr: float | None = None,
  ) -> None:
    """Restore Adam checkpoints (including model_500.pt) while preserving fused GPU kernels."""
    restore_adam_state_dict_preserving_fused(self.actor_optimizer, actor_sd)
    restore_adam_state_dict_preserving_fused(self.critic_optimizer, critic_sd)
    if self.cfg.critic_weight_decay > 0.0:
      for g in self.critic_optimizer.param_groups:
        g["weight_decay"] = float(self.cfg.critic_weight_decay)
        if "decoupled_weight_decay" in g:
          g["decoupled_weight_decay"] = True
    if actor_lr is not None:
      self.actor_lr = float(actor_lr)
    else:
      self.actor_lr = float(self.actor_optimizer.param_groups[0]["lr"])
    if critic_lr is not None:
      self.critic_lr = float(critic_lr)
    else:
      self.critic_lr = float(self.critic_optimizer.param_groups[0]["lr"])
    self._sync_lr_tensors()

  @torch.no_grad()
  def act(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
    with _precision_context(self.precision, self.device):
      actions = self.policy.act(obs)
      values = self.policy.evaluate(obs)
      logp = self.policy.get_actions_log_prob(actions)
    return (
      actions.float(),
      values.float(),
      logp.float(),
      self.policy.action_mean.float().clone(),
      self.policy.action_std.float().clone(),
    )

  def export_scaler_state_dicts(
    self,
  ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Export GradScaler state dicts when fp16 scaling is active."""
    if not self.actor_scaler.is_enabled():
      return None, None
    return self.actor_scaler.state_dict(), self.critic_scaler.state_dict()

  def load_scaler_state_dicts(
    self,
    actor_scaler_sd: dict[str, Any] | None,
    critic_scaler_sd: dict[str, Any] | None,
  ) -> None:
    """Restore optional GradScaler state dicts when fp16 scaling is active."""
    if actor_scaler_sd and self.actor_scaler.is_enabled():
      self.actor_scaler.load_state_dict(actor_scaler_sd)
    if critic_scaler_sd and self.critic_scaler.is_enabled():
      self.critic_scaler.load_state_dict(critic_scaler_sd)

  @torch.no_grad()
  def act_inference(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
    with _precision_context(self.precision, self.device):
      return self.policy.act_inference(obs)

  @torch.no_grad()
  def evaluate(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
    with _precision_context(self.precision, self.device):
      return self.policy.evaluate(obs).float()

  @staticmethod
  def _clamp_scaler_min_scale(scaler: GradScaler, min_scale: float = 1.0) -> None:
    """Prevent FP32 GradScaler._scale underflow to 0.0 (inv_scale=+Inf -> NaN weights)."""
    scale_t = getattr(scaler, "_scale", None)
    if scale_t is not None:
      scale_t.clamp_min_(min_scale)

  def _allreduce_grads(self, params: list[nn.Parameter]) -> None:
    """Fallback manual allreduce when DDP buckets are inactive (e.g. unit-test hooks)."""
    if not self.is_distributed or self.world_size <= 1:
      return
    inv_w = 1.0 / float(self.world_size)
    for p in params:
      if p.grad is not None:
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.mul_(inv_w)

  def _step_actor_minibatch(
    self,
    obs_mb: dict[str, torch.Tensor],
    actions_mb: torch.Tensor,
    adv_mb: torch.Tensor,
    old_logp_mb: torch.Tensor,
    old_mu_mb: torch.Tensor,
    old_sigma_mb: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with _amp_autocast(self.precision, self.device):
      if self._actor_ddp is not None:
        mu_batch, sigma_batch = self._actor_ddp(obs_mb)
      else:
        mu_batch, sigma_batch = self.policy.compute_action_dist_params(obs_mb)

    actor_loss, surrogate_loss, ent_mean, kl_mean = self._ppo_actor_loss_fn(
      mu_batch,
      sigma_batch,
      actions_mb,
      adv_mb,
      old_logp_mb,
      old_mu_mb,
      old_sigma_mb,
      self.cfg.clip_param,
      self.cfg.entropy_coef,
    )

    self.actor_optimizer.zero_grad(set_to_none=True)
    if self.actor_scaler.is_enabled():
      self.actor_scaler.scale(actor_loss).backward()
      # When DDP buckets are active, AllReduce already ran overlapped during backward() BEFORE unscale_().
      if self._actor_ddp is None:
        self._allreduce_grads(self._actor_params)
      self.actor_scaler.unscale_(self.actor_optimizer)
      grad_norm = nn.utils.clip_grad_norm_(self._actor_params, self.cfg.max_grad_norm)
      bad_grad = ~torch.isfinite(grad_norm)
      self.actor_scaler.step(self.actor_optimizer)
      self.actor_scaler.update()
      self._clamp_scaler_min_scale(self.actor_scaler)
    else:
      actor_loss.backward()
      if self._actor_ddp is None:
        self._allreduce_grads(self._actor_params)
      grad_norm = nn.utils.clip_grad_norm_(self._actor_params, self.cfg.max_grad_norm)
      bad_grad = ~torch.isfinite(grad_norm)
      found_inf = getattr(self.actor_optimizer, "found_inf", None)
      if found_inf is not None:
        found_inf.copy_(bad_grad.to(torch.float32))
        self.actor_optimizer.step()
      elif not bool(bad_grad.item()):
        self.actor_optimizer.step()

    return (
      surrogate_loss.detach().to(torch.float64),
      ent_mean.detach().to(torch.float64),
      kl_mean.detach().to(torch.float64),
      bad_grad.detach().to(torch.float64),
    )

  def _step_critic_minibatch(
    self,
    obs_mb: dict[str, torch.Tensor],
    target_values_mb: torch.Tensor,
    returns_mb: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    with _amp_autocast(self.precision, self.device):
      if self._critic_ddp is not None:
        value_batch = self._critic_ddp(obs_mb)
      else:
        value_batch = self.policy.evaluate(obs_mb)
    value_batch = value_batch.float()

    if self.cfg.use_clipped_value_loss:
      value_clipped = target_values_mb + (value_batch - target_values_mb).clamp(
        -self.cfg.clip_param, self.cfg.clip_param
      )
      v_loss = torch.max(
        (value_batch - returns_mb).pow(2), (value_clipped - returns_mb).pow(2)
      ).mean()
    else:
      v_loss = (returns_mb - value_batch).pow(2).mean()

    critic_loss = self.cfg.value_loss_coef * v_loss
    self.critic_optimizer.zero_grad(set_to_none=True)
    if self.critic_scaler.is_enabled():
      self.critic_scaler.scale(critic_loss).backward()
      if self._critic_ddp is None:
        self._allreduce_grads(self._critic_params)
      self.critic_scaler.unscale_(self.critic_optimizer)
      grad_norm = nn.utils.clip_grad_norm_(self._critic_params, self.cfg.max_grad_norm)
      bad_grad = ~torch.isfinite(grad_norm)
      self.critic_scaler.step(self.critic_optimizer)
      self.critic_scaler.update()
      self._clamp_scaler_min_scale(self.critic_scaler)
    else:
      critic_loss.backward()
      if self._critic_ddp is None:
        self._allreduce_grads(self._critic_params)
      grad_norm = nn.utils.clip_grad_norm_(self._critic_params, self.cfg.max_grad_norm)
      bad_grad = ~torch.isfinite(grad_norm)
      found_inf = getattr(self.critic_optimizer, "found_inf", None)
      if found_inf is not None:
        found_inf.copy_(bad_grad.to(torch.float32))
        self.critic_optimizer.step()
      elif not bool(bad_grad.item()):
        self.critic_optimizer.step()

    return v_loss.detach().to(torch.float64), bad_grad.detach().to(torch.float64)

  def update(self) -> dict[str, float]:
    assert self.storage is not None
    self._sync_lr_tensors()

    # Coalesce all 6 metrics in ONE GPU float64 buffer -> 1 D2H sync per update()!
    actor_metrics_gpu = torch.zeros(4, device=self.device, dtype=torch.float64)
    critic_metrics_gpu = torch.zeros(2, device=self.device, dtype=torch.float64)
    n_updates = 0

    default_stream = torch.cuda.current_stream(self.device) if self.is_cuda else None
    critic_stream = self._critic_stream

    with _tf32_scope(self.precision, self.device):
      for (
        obs_mb,
        actions_mb,
        target_values_mb,
        adv_mb,
        returns_mb,
        old_logp_mb,
        old_mu_mb,
        old_sigma_mb,
      ) in self.storage.mini_batch_generator(
        self.cfg.num_mini_batches, self.cfg.num_learning_epochs
      ):
        if critic_stream is not None and default_stream is not None:
          critic_stream.wait_stream(default_stream)
          for k in ("critic", "critic_task", "action"):
            obs_mb[k].record_stream(critic_stream)
          target_values_mb.record_stream(critic_stream)
          returns_mb.record_stream(critic_stream)
          with torch.cuda.stream(critic_stream):
            v_loss, c_bad = self._step_critic_minibatch(
              obs_mb, target_values_mb, returns_mb
            )
            critic_metrics_gpu[0] += v_loss
            critic_metrics_gpu[1] += c_bad

          s_loss, ent, kl, a_bad = self._step_actor_minibatch(
            obs_mb, actions_mb, adv_mb, old_logp_mb, old_mu_mb, old_sigma_mb
          )
          actor_metrics_gpu[0] += s_loss
          actor_metrics_gpu[1] += ent
          actor_metrics_gpu[2] += kl
          actor_metrics_gpu[3] += a_bad
        else:
          s_loss, ent, kl, a_bad = self._step_actor_minibatch(
            obs_mb, actions_mb, adv_mb, old_logp_mb, old_mu_mb, old_sigma_mb
          )
          v_loss, c_bad = self._step_critic_minibatch(
            obs_mb, target_values_mb, returns_mb
          )
          actor_metrics_gpu[0] += s_loss
          actor_metrics_gpu[1] += ent
          actor_metrics_gpu[2] += kl
          actor_metrics_gpu[3] += a_bad
          critic_metrics_gpu[0] += v_loss
          critic_metrics_gpu[1] += c_bad

        n_updates += 1
    if critic_stream is not None and default_stream is not None:
      default_stream.wait_stream(critic_stream)

    self.storage.clear()
    denom = float(max(n_updates, 1))
    metrics_gpu = torch.cat(
      (
        critic_metrics_gpu[0:1] / denom,
        actor_metrics_gpu[0:3] / denom,
        actor_metrics_gpu[3:4],
        critic_metrics_gpu[1:2],
      )
    )
    if self.is_distributed and self.world_size > 1:
      dist.all_reduce(metrics_gpu, op=dist.ReduceOp.SUM)
      metrics_gpu[:4] /= float(self.world_size)

    # Exact GPU float64 adaptive KL-LR update for BOTH actor & critic (matching original ScaleBFM)
    # before the single coalesced D2H readback.
    if (
      self.cfg.schedule == "adaptive"
      and self.cfg.desired_kl > 0.0
      and self._actor_lr_fp64 is not None
      and self._actor_lr_gpu is not None
      and self._critic_lr_fp64 is not None
      and self._critic_lr_gpu is not None
    ):
      kl_t = metrics_gpu[3]
      a_bad_t = metrics_gpu[4]
      max_bad = float(max(n_updates, 1) * self.world_size)
      # Never ratchet LR when all Actor minibatches were skipped (non-finite) or KL is non-finite.
      has_valid_actor_step = (a_bad_t < max_bad) & torch.isfinite(kl_t)
      high_kl = has_valid_actor_step & (kl_t > (self.cfg.desired_kl * 2.0))
      low_kl = (
        has_valid_actor_step & (kl_t < (self.cfg.desired_kl / 2.0)) & (kl_t > 0.0)
      )
      a_lr_down = (self._actor_lr_fp64 / 1.5).clamp_min(self.cfg.min_actor_lr)
      a_lr_up = (self._actor_lr_fp64 * 1.5).clamp_max(self.cfg.max_actor_lr)
      new_a_lr = torch.where(
        high_kl, a_lr_down, torch.where(low_kl, a_lr_up, self._actor_lr_fp64)
      )
      c_lr_down = (self._critic_lr_fp64 / 1.5).clamp_min(self.cfg.min_critic_lr)
      c_lr_up = (self._critic_lr_fp64 * 1.5).clamp_max(self.cfg.max_critic_lr)
      new_c_lr = torch.where(
        high_kl, c_lr_down, torch.where(low_kl, c_lr_up, self._critic_lr_fp64)
      )
      self._actor_lr_fp64.copy_(new_a_lr)
      self._critic_lr_fp64.copy_(new_c_lr)
      if self.is_distributed and self.world_size > 1:
        lr_pair = torch.stack((self._actor_lr_fp64, self._critic_lr_fp64))
        dist.broadcast(lr_pair, src=0)
        self._actor_lr_fp64.copy_(lr_pair[0])
        self._critic_lr_fp64.copy_(lr_pair[1])
      self._actor_lr_gpu.copy_(self._actor_lr_fp64.to(torch.float32))
      self._critic_lr_gpu.copy_(self._critic_lr_fp64.to(torch.float32))
      packed = torch.cat(
        (metrics_gpu, self._actor_lr_fp64.view(1), self._critic_lr_fp64.view(1))
      )
      # SINGLE coalesced D2H sync for the ENTIRE PPO update!
      v_avg, s_avg, e_avg, kl_avg, a_bad_n, c_bad_n, new_a_lr_val, new_c_lr_val = (
        packed.tolist()
      )
      self.actor_lr = float(new_a_lr_val)
      self.critic_lr = float(new_c_lr_val)
    else:
      v_avg, s_avg, e_avg, kl_avg, a_bad_n, c_bad_n = metrics_gpu.tolist()
      max_bad = float(max(n_updates, 1) * self.world_size)
      if (
        self.cfg.schedule == "adaptive"
        and self.cfg.desired_kl > 0.0
        and a_bad_n < max_bad
        and math.isfinite(kl_avg)
      ):
        if kl_avg > self.cfg.desired_kl * 2.0:
          self.actor_lr = max(self.cfg.min_actor_lr, self.actor_lr / 1.5)
          self.critic_lr = max(self.cfg.min_critic_lr, self.critic_lr / 1.5)
        elif kl_avg < self.cfg.desired_kl / 2.0 and kl_avg > 0.0:
          self.actor_lr = min(self.cfg.max_actor_lr, self.actor_lr * 1.5)
          self.critic_lr = min(self.cfg.max_critic_lr, self.critic_lr * 1.5)
        self._sync_lr_tensors()

    return {
      "loss/value": float(v_avg),
      "loss/surrogate": float(s_avg),
      "loss/entropy": float(e_avg),
      "train/kl": float(kl_avg),
      "train/actor_lr": float(self.actor_lr),
      "train/critic_lr": float(self.critic_lr),
      "train/nonfinite_actor_steps": float(a_bad_n),
      "train/nonfinite_critic_steps": float(c_bad_n),
    }
