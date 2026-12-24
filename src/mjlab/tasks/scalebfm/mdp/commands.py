"""ScaleBFM MotionCommand on MLAB4_Fast: GPU-Resident Cache + Tier 1 EnvFullStepGraph + Dedup Obs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch

from mjlab.entity import Entity
from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.tasks.scalebfm.data.memmap_bank import (
  GpuMotionBankCache,
  MotionBankStorageDtype,
  MotionMemmapBank,
)
from mjlab.tasks.scalebfm.mdp.math_utils import calc_heading_quat_inv, quat_to_tan_norm
from mjlab.utils.lab_api.math import (
  quat_apply,
  quat_conjugate,
  quat_error_magnitude,
  quat_from_euler_xyz,
  quat_inv,
  quat_mul,
  sample_uniform,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

# Standard union of Actor (0,1,2,3,4,-1) and Critic (0,1,2,4,8,16,32) future frames: 9 unique frames!
_DEFAULT_UNION_FUTURE_IDX: tuple[int, ...] = (0, 1, 2, 3, 4, 8, 16, 32, -1)
_DEFAULT_UNION_POS: dict[int, int] = {
  v: i for i, v in enumerate(_DEFAULT_UNION_FUTURE_IDX)
}


def _compute_union_task_obs_eager(
  bp: torch.Tensor,
  bq: torch.Tensor,
  env_origins_xy: torch.Tensor,
  robot_anchor_pos_w: torch.Tensor,
  robot_anchor_quat_w: torch.Tensor,
  robot_body_pos_w: torch.Tensor,
  robot_body_quat_w: torch.Tensor,
  q_inv_base: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
  """Pure-FP32 union future task obs math (fusable via torch.compile, zero bp.clone())."""
  num_envs, nf, nb, _ = bp.shape
  origin_xyz = torch.nn.functional.pad(env_origins_xy, (0, 1))[:, None, None, :]
  bp_w = bp + origin_xyz
  q_inv = q_inv_base[:, None, None, :].expand(num_envs, nf, nb, 4)

  target_pos = quat_apply(q_inv, bp_w - robot_anchor_pos_w[:, None, None, :]).reshape(
    num_envs, nf, nb * 3
  )
  target_pos_rel = quat_apply(q_inv, bp_w - robot_body_pos_w[:, None, :, :]).reshape(
    num_envs, nf, nb * 3
  )
  # Reuse target_rot_q = q_inv * bq and hoist rob_bq_conj * q_fwd outside nf=9 by associativity!
  target_rot_q = quat_mul(q_inv, bq)
  target_rot = quat_to_tan_norm(target_rot_q).reshape(num_envs, nf, nb * 6)

  rob_conj_fwd = quat_mul(
    quat_conjugate(robot_body_quat_w),
    robot_anchor_quat_w[:, None, :].expand(num_envs, nb, 4),
  )
  rel_base = quat_mul(
    target_rot_q, rob_conj_fwd[:, None, :, :].expand(num_envs, nf, nb, 4)
  )
  target_rot_rel = quat_to_tan_norm(rel_base).reshape(num_envs, nf, nb * 6)
  return target_pos, target_pos_rel, target_rot, target_rot_rel


_COMPILED_UNION_TASK_OBS_FN: Any | None = None
_COMPILED_UNION_TASK_OBS_INIT: bool = False


def _get_union_task_obs_fn(device: torch.device) -> Any:
  """Return Inductor-compiled union task obs kernel on CUDA (eager on CPU/fallback)."""
  global _COMPILED_UNION_TASK_OBS_FN, _COMPILED_UNION_TASK_OBS_INIT
  if device.type != "cuda":
    return _compute_union_task_obs_eager
  if not _COMPILED_UNION_TASK_OBS_INIT:
    _COMPILED_UNION_TASK_OBS_INIT = True
    try:
      _COMPILED_UNION_TASK_OBS_FN = torch.compile(
        _compute_union_task_obs_eager, mode="default"
      )
    except Exception:
      _COMPILED_UNION_TASK_OBS_FN = _compute_union_task_obs_eager
  return _COMPILED_UNION_TASK_OBS_FN or _compute_union_task_obs_eager


@dataclass(kw_only=True)
class BfmMotionCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  train_bank_dir: str = ""
  test_bank_dir: str = ""
  anchor_body_name: str = "pelvis"
  body_names: tuple[str, ...] = ()
  mode_candidates: dict[str, tuple[str, ...]] = field(default_factory=dict)
  pose_range: dict[str, tuple[float, float]] = field(
    default_factory=lambda: {
      "x": (-0.05, 0.05),
      "y": (-0.05, 0.05),
      "z": (-0.01, 0.01),
      "roll": (-0.1, 0.1),
      "pitch": (-0.1, 0.1),
      "yaw": (-0.2, 0.2),
    }
  )
  velocity_range: dict[str, tuple[float, float]] = field(
    default_factory=lambda: {
      "x": (-0.5, 0.5),
      "y": (-0.5, 0.5),
      "z": (-0.2, 0.2),
      "roll": (-0.52, 0.52),
      "pitch": (-0.52, 0.52),
      "yaw": (-0.78, 0.78),
    }
  )
  joint_position_range: tuple[float, float] = (-0.1, 0.1)
  ref_frame_buffer_size: int = 33
  rand_timestep_range: tuple[int, int] = (5, 33)
  adaptive_sampling: bool = True
  adaptive_alpha: float = 0.2
  fixed_mode_index: int | None = None
  # Optional mode indices to exclude from random training sampling while keeping
  # the full mode_table index layout intact for checkpoint / ONNX compatibility.
  excluded_mode_indices: tuple[int, ...] = ()
  # L1: GPU-resident motion bank cache ("auto" uses GPU cache on CUDA with CPU memmap fallback).
  motion_bank_mode: Literal["auto", "gpu_cache", "cpu_memmap"] = "auto"
  motion_bank_dtype: MotionBankStorageDtype = "auto"
  gpu_cache_max_bytes: int | None = None
  gpu_cache_vram_fraction: float = 0.20

  def build(self, env: ManagerBasedRlEnv) -> BfmMotionCommand:
    return BfmMotionCommand(self, env)


class BfmMotionCommand(CommandTerm):
  """Multi-motion, 8-mode masked global tracking command with GPU cache & CUDA Graph support."""

  cfg: BfmMotionCommandCfg

  def __init__(self, cfg: BfmMotionCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]
    self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
    self.motion_anchor_body_index = cfg.body_names.index(cfg.anchor_body_name)
    self.body_indexes = torch.tensor(
      self.robot.find_bodies(cfg.body_names, preserve_order=True)[0],
      dtype=torch.long,
      device=self.device,
    )
    nb = len(cfg.body_names)
    self.non_anchor_body_indices = torch.tensor(
      [i for i in range(nb) if i != self.motion_anchor_body_index],
      dtype=torch.long,
      device=self.device,
    )

    if not cfg.train_bank_dir:
      raise ValueError("BfmMotionCommandCfg.train_bank_dir must be specified.")
    self.train_bank = MotionMemmapBank(cfg.train_bank_dir)
    assert tuple(self.train_bank.body_names) == tuple(cfg.body_names), (
      f"Bank body_names mismatch: {self.train_bank.body_names} != {cfg.body_names}"
    )

    entity_jnames = list(self.robot.joint_names)
    self._bank_to_entity_jidx = torch.tensor(
      [self.train_bank.joint_names.index(jn) for jn in entity_jnames],
      dtype=torch.long,
    )
    self._bank_to_entity_jidx_gpu = self._bank_to_entity_jidx.to(self.device)

    self.test_bank: MotionMemmapBank | None = None
    if cfg.test_bank_dir and Path(cfg.test_bank_dir).exists():
      self.test_bank = MotionMemmapBank(cfg.test_bank_dir)

    self.active_bank: MotionMemmapBank = self.train_bank
    self.is_evaluating: bool = False

    # L1: Auto-initialize GPU-resident motion bank cache on CUDA.
    self._train_gpu_cache: GpuMotionBankCache | None = None
    self._test_gpu_cache: GpuMotionBankCache | None = None
    self._active_gpu_cache: GpuMotionBankCache | None = None
    self._use_gpu_cache: bool = False
    if (
      cfg.motion_bank_mode != "cpu_memmap" and torch.device(self.device).type == "cuda"
    ):
      try:
        self._train_gpu_cache = GpuMotionBankCache(
          self.train_bank,
          self.device,
          bank_to_entity_jidx=self._bank_to_entity_jidx,
          max_vram_bytes=cfg.gpu_cache_max_bytes,
          vram_fraction=cfg.gpu_cache_vram_fraction,
          storage_dtype=cfg.motion_bank_dtype,
          anchor_body_index=self.motion_anchor_body_index,
        )
        self._active_gpu_cache = self._train_gpu_cache
        self._use_gpu_cache = True
      except MemoryError as exc:
        if cfg.motion_bank_mode == "gpu_cache":
          raise
        print(
          f"[WARN] BfmMotionCommand: GpuMotionBankCache unavailable ({exc}); "
          "falling back to race-free CPU MotionMemmapBank.",
          flush=True,
        )

    idx_device = self.device if self._use_gpu_cache else torch.device("cpu")
    self.motion_ids = torch.zeros(self.num_envs, dtype=torch.long, device=idx_device)
    self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=idx_device)
    self.motion_sampling_prob = torch.ones(
      self.train_bank.num_motions, dtype=torch.float32, device=idx_device
    )
    self._fail_counts = torch.zeros(
      self.train_bank.num_motions, dtype=torch.float32, device=idx_device
    )
    self._visit_counts = torch.zeros(
      self.train_bank.num_motions, dtype=torch.float32, device=idx_device
    )

    # Pre-allocated range tensors on device (zero per-reset host->device allocation).
    pr = cfg.pose_range
    self._pose_ranges = torch.tensor(
      [pr.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")],
      device=self.device,
      dtype=torch.float32,
    )
    vr = cfg.velocity_range
    self._vel_ranges = torch.tensor(
      [vr.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")],
      device=self.device,
      dtype=torch.float32,
    )

    # Control mode table (8 modes x 14 links) + precomputed mode_mapping tables.
    assert len(cfg.mode_candidates) > 0, "mode_candidates must be non-empty"
    self._mode_table = torch.zeros(
      (len(cfg.mode_candidates), nb),
      device=self.device,
      dtype=torch.float32,
    )
    self.mode_names: list[str] = []
    for mode_idx, (mode_name, link_names) in enumerate(cfg.mode_candidates.items()):
      self.mode_names.append(mode_name)
      for name in link_names:
        assert name in cfg.body_names, (
          f"Link {name} in mode {mode_name} missing from body_names"
        )
        self._mode_table[mode_idx, cfg.body_names.index(name)] = 1.0

    excluded = {int(i) for i in cfg.excluded_mode_indices}
    sampleable = [i for i in range(len(cfg.mode_candidates)) if i not in excluded]
    if not sampleable:
      raise ValueError(
        f"excluded_mode_indices={cfg.excluded_mode_indices} leaves no sampleable modes"
      )
    self._sampleable_mode_ids = torch.tensor(
      sampleable, device=self.device, dtype=torch.long
    )

    self._mode_ids = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
    self._mode = torch.ones(
      (self.num_envs, nb), device=self.device, dtype=torch.float32
    )
    self._mode_mapping_tables: dict[tuple[tuple[int, ...], bool], torch.Tensor] = {}
    self._resample_modes(torch.arange(self.num_envs, device=self.device))

    self._rand_timestep = torch.randint(
      low=cfg.rand_timestep_range[0],
      high=cfg.rand_timestep_range[1],
      size=(self.num_envs, 1),
      dtype=torch.long,
      device=idx_device,
    )

    # Static buffers for CUDA-Graph-safe wraparound tracking and union future indices.
    self._wrap_mask_buf = torch.zeros(
      self.num_envs, device=self.device, dtype=torch.bool
    )
    self._union_idx_tensor = torch.tensor(
      _DEFAULT_UNION_FUTURE_IDX, dtype=torch.long, device=idx_device
    )
    self._union_neg_mask = self._union_idx_tensor < 0
    self._subset_idx_cache: dict[tuple[int, ...], torch.Tensor] = {}
    self._custom_idx_cache: dict[tuple[int, ...], torch.Tensor] = {}
    self._last_compute_dt: float | torch.Tensor = float(env.step_dt)

    # Cached current-step reference tensors on GPU (refreshed each step & reset).
    nj = len(entity_jnames)
    self._cur_joint_pos = torch.zeros((self.num_envs, nj), device=self.device)
    self._cur_joint_vel = torch.zeros((self.num_envs, nj), device=self.device)
    self._cur_body_pos_w = torch.zeros((self.num_envs, nb, 3), device=self.device)
    self._cur_body_quat_w = torch.zeros((self.num_envs, nb, 4), device=self.device)
    self._cur_body_quat_w[..., 0] = 1.0
    self._cur_body_lin_vel_w = torch.zeros((self.num_envs, nb, 3), device=self.device)
    self._cur_body_ang_vel_w = torch.zeros((self.num_envs, nb, 3), device=self.device)
    self._future_cache: dict[tuple[int, ...], dict[str, torch.Tensor]] = {}
    self._step_obs_cache: dict[object, object] = {}

    # ScaleBFM 12 tracking metrics.
    for k in (
      "error_anchor_height",
      "error_anchor_pos",
      "error_anchor_rot",
      "error_anchor_lin_vel",
      "error_anchor_ang_vel",
      "error_body_pos_g",
      "error_body_pos",
      "error_body_pos_relative",
      "error_body_rot",
      "error_body_rot_relative",
      "error_joint_pos",
      "error_joint_vel",
    ):
      self.metrics[k] = torch.zeros(self.num_envs, device=self.device)

    all_ids = torch.arange(self.num_envs, dtype=torch.long, device=idx_device)
    self._sample_motion_ids(all_ids)
    self._refresh_current_step_gpu()

  @property
  def using_gpu_cache(self) -> bool:
    return self._use_gpu_cache and self._active_gpu_cache is not None

  def is_masked_graph_compatible(self) -> tuple[bool, str]:
    if self.using_gpu_cache:
      return True, "ok"
    return (
      False,
      "using CPU MotionMemmapBank (set motion_bank_mode='gpu_cache' or 'auto' on CUDA)",
    )

  def graph_signature(self) -> tuple[object, ...]:
    return (
      bool(self.is_evaluating),
      id(self._active_gpu_cache),
      self.cfg.fixed_mode_index,
    )

  def _clear_step_caches(self) -> None:
    self._future_cache.clear()
    self._step_obs_cache.clear()

  def set_eval_mode(
    self,
    evaluating: bool,
    use_test_set: bool = True,
    fixed_mode_index: int | None = None,
  ) -> None:
    self.is_evaluating = evaluating
    self.cfg.fixed_mode_index = fixed_mode_index
    if evaluating and use_test_set and self.test_bank is not None:
      self.active_bank = self.test_bank
      if self._use_gpu_cache:
        if self._test_gpu_cache is None:
          self._test_gpu_cache = GpuMotionBankCache(
            self.test_bank,
            self.device,
            bank_to_entity_jidx=self._bank_to_entity_jidx,
            max_vram_bytes=self.cfg.gpu_cache_max_bytes,
            vram_fraction=self.cfg.gpu_cache_vram_fraction,
            storage_dtype=self.cfg.motion_bank_dtype,
            anchor_body_index=self.motion_anchor_body_index,
          )
        self._active_gpu_cache = self._test_gpu_cache
    else:
      self.active_bank = self.train_bank
      if self._use_gpu_cache:
        self._active_gpu_cache = self._train_gpu_cache
    self._clear_step_caches()

  def maybe_prefetch_gpu_cache(self) -> bool:
    """Kick off async PCIe shard prefetch into inactive GPU half-bank during PPO update."""
    if not self.using_gpu_cache or self.is_evaluating:
      return False
    assert self._train_gpu_cache is not None
    return self._train_gpu_cache.start_async_prefetch(
      self.motion_ids, sampling_probs=self.motion_sampling_prob
    )

  def maybe_swap_gpu_cache(self) -> bool:
    """Atomically activate a completed background GPU shard (zero CUDA Graph recapture)."""
    if not self.using_gpu_cache or self.is_evaluating:
      return False
    assert self._train_gpu_cache is not None
    return self._train_gpu_cache.try_swap_prefetched_half(
      sampling_probs=self.motion_sampling_prob
    )

  def _resample_modes(self, env_ids: torch.Tensor) -> None:
    if self.cfg.fixed_mode_index is not None:
      mode_ids = torch.full(
        (len(env_ids),),
        self.cfg.fixed_mode_index,
        device=self.device,
        dtype=torch.long,
      )
    else:
      pick = torch.randint(
        0,
        self._sampleable_mode_ids.shape[0],
        (len(env_ids),),
        device=self.device,
        dtype=torch.long,
      )
      mode_ids = self._sampleable_mode_ids[pick]
    self._mode_ids[env_ids] = mode_ids
    self._mode[env_ids] = self._mode_table[mode_ids]

  def _resample_modes_masked(self, mask: torch.Tensor) -> None:
    if self.cfg.fixed_mode_index is not None:
      new_ids = torch.full_like(self._mode_ids, self.cfg.fixed_mode_index)
    else:
      pick = torch.randint(
        0,
        self._sampleable_mode_ids.shape[0],
        (self.num_envs,),
        device=self.device,
        dtype=torch.long,
      )
      new_ids = self._sampleable_mode_ids[pick]
    torch.where(mask, new_ids, self._mode_ids, out=self._mode_ids)
    self._mode.copy_(self._mode_table[self._mode_ids])

  def get_mode_mapping(
    self,
    feature_dims_per_link: tuple[int, ...] = (3, 3, 6, 6),
    with_time: bool = True,
  ) -> torch.Tensor:
    """O(1) precomputed mode_mapping lookup `(num_modes, feat_dim)[mode_ids]`."""
    key = (tuple(feature_dims_per_link), bool(with_time))
    table = self._mode_mapping_tables.get(key)
    if table is None:
      m = self._mode_table  # (M, nb)
      parts = [
        m.unsqueeze(-1).expand(-1, -1, d).reshape(m.shape[0], -1)
        for d in feature_dims_per_link
      ]
      if with_time:
        parts.append(torch.ones((m.shape[0], 1), device=m.device, dtype=torch.float32))
      table = torch.cat(parts, dim=-1).contiguous()
      self._mode_mapping_tables[key] = table
    return table[self._mode_ids]

  def _sample_motion_ids(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    if n == 0:
      return
    if self.using_gpu_cache:
      assert self._active_gpu_cache is not None
      cache = self._active_gpu_cache
      env_ids_gpu = env_ids.to(device=self.device)
      if self.is_evaluating:
        n_avail = (
          cache.bank.num_motions
          if cache.is_full_bank
          else max(cache._half_clip_counts[cache._active_half], 1)
        )
        base = 0 if cache.is_full_bank else cache._active_half * cache.half_clips_cap
        mids = base + (torch.arange(n, dtype=torch.long, device=self.device) % n_avail)
        self.motion_ids[env_ids_gpu] = mids
        self.time_steps[env_ids_gpu] = 0
      else:
        mids = torch.multinomial(
          cache.sampling_weights, num_samples=n, replacement=True
        )
        self.motion_ids[env_ids_gpu] = mids
        lengths = cache.time_totals[mids]
        max_start = torch.clamp(lengths - 2, min=1)
        self.time_steps[env_ids_gpu] = (
          torch.rand(n, device=self.device) * max_start.float()
        ).long()
        gids = cache.global_motion_ids[mids]
        self._visit_counts.index_add_(
          0, gids, torch.ones(n, dtype=torch.float32, device=self.device)
        )
      return

    env_ids_cpu = env_ids.detach().cpu()
    if self.is_evaluating:
      mids = torch.arange(n, dtype=torch.long) % self.active_bank.num_motions
      self.motion_ids[env_ids_cpu] = mids
      self.time_steps[env_ids_cpu] = 0
    else:
      probs = self.motion_sampling_prob
      mids = torch.multinomial(probs, num_samples=n, replacement=True)
      self.motion_ids[env_ids_cpu] = mids
      lengths = self.active_bank.time_totals[mids]
      max_start = torch.clamp(lengths - 2, min=1)
      self.time_steps[env_ids_cpu] = (torch.rand(n) * max_start.float()).long()
      self._visit_counts.scatter_add_(0, mids, torch.ones(n, dtype=torch.float32))

  def update_adaptive_sampling(self) -> None:
    """Update motion sampling probabilities from per-clip failure rate (zero-sync on GPU)."""
    if not self.cfg.adaptive_sampling or self.is_evaluating:
      return
    if self.using_gpu_cache:
      # 100% GPU-resident branchless EMA update: zero D2H/H2D copies and zero host sync!
      visited = self._visit_counts > 0
      fail_rate = self._fail_counts / self._visit_counts.clamp_min(1.0)
      alpha = float(self.cfg.adaptive_alpha)
      target = (1.0 - alpha) * (fail_rate + 0.05) + alpha
      updated = (0.8 * self.motion_sampling_prob + 0.2 * target).clamp_(
        min=0.05, max=10.0
      )
      torch.where(
        visited, updated, self.motion_sampling_prob, out=self.motion_sampling_prob
      )
      self._fail_counts.zero_()
      self._visit_counts.zero_()
      if self._train_gpu_cache is not None:
        self._train_gpu_cache.sync_sampling_weights(self.motion_sampling_prob)
      return

    fail_cpu = self._fail_counts.detach().cpu()
    visit_cpu = self._visit_counts.detach().cpu()
    visited = visit_cpu > 0
    if not torch.any(visited):
      return
    fail_rate = torch.zeros_like(fail_cpu)
    fail_rate[visited] = fail_cpu[visited] / visit_cpu[visited].clamp_min(1.0)
    alpha = self.cfg.adaptive_alpha
    target = (1.0 - alpha) * (fail_rate + 0.05) + alpha * 1.0
    self.motion_sampling_prob[visited] = (
      0.8 * self.motion_sampling_prob[visited] + 0.2 * target[visited]
    )
    self.motion_sampling_prob.clamp_(min=0.05, max=10.0)
    self._fail_counts.zero_()
    self._visit_counts.zero_()

  def motion_time_out_mask(self) -> torch.Tensor:
    """Pure GPU (when cached) or CPU-fallback termination mask for clip end."""
    if self.using_gpu_cache:
      assert self._active_gpu_cache is not None
      return self.time_steps >= (
        self._active_gpu_cache.time_totals[self.motion_ids] - 1
      )
    done_cpu = self.time_steps >= (self.active_bank.time_totals[self.motion_ids] - 1)
    return done_cpu.to(device=self.device)

  def _global_time_index(self) -> torch.Tensor:
    mids = self.motion_ids
    if self.using_gpu_cache:
      assert self._active_gpu_cache is not None
      totals = self._active_gpu_cache.time_totals[mids]
      ts = torch.clamp(self.time_steps, min=0).minimum(totals - 1)
      return self._active_gpu_cache.time_offsets[mids] + ts
    ts = torch.clamp(
      self.time_steps,
      min=torch.zeros_like(self.time_steps),
      max=self.active_bank.time_totals[mids] - 1,
    )
    return self.active_bank.time_offsets[mids] + ts

  def _global_time_indices_from_tensor(
    self, idx: torch.Tensor, has_neg: bool
  ) -> tuple[torch.Tensor, torch.Tensor]:
    idx_exp = idx.unsqueeze(0).expand(self.num_envs, -1)
    if has_neg:
      frame_offsets = torch.where(
        idx.unsqueeze(0) < 0,
        self._rand_timestep.expand(-1, idx.shape[0]),
        idx_exp,
      )
    else:
      frame_offsets = idx_exp
    mids = self.motion_ids
    ts = self.time_steps.unsqueeze(-1) + frame_offsets
    if self.using_gpu_cache:
      assert self._active_gpu_cache is not None
      totals = self._active_gpu_cache.time_totals[mids].unsqueeze(-1)
      ts = ts.clamp_min(0).minimum(totals - 1)
      global_idx = self._active_gpu_cache.time_offsets[mids].unsqueeze(-1) + ts
      return global_idx, frame_offsets
    totals = self.active_bank.time_totals[mids].unsqueeze(-1)
    ts = torch.clamp(ts, min=torch.zeros_like(totals), max=totals - 1)
    global_idx = self.active_bank.time_offsets[mids].unsqueeze(-1) + ts
    return global_idx, frame_offsets

  def _global_time_indices_manual(
    self, future_idx: Sequence[int]
  ) -> tuple[torch.Tensor, torch.Tensor]:
    key = tuple(future_idx)
    idx_dev = self.device if self.using_gpu_cache else torch.device("cpu")
    idx = self._custom_idx_cache.get(key)
    if idx is None or idx.device != idx_dev:
      idx = torch.tensor(key, dtype=torch.long, device=idx_dev)
      self._custom_idx_cache[key] = idx
    has_neg = any(v < 0 for v in key)
    return self._global_time_indices_from_tensor(idx, has_neg)

  def _refresh_current_step_gpu(self) -> None:
    self._clear_step_caches()
    gidx = self._global_time_index()
    if self.using_gpu_cache:
      assert self._active_gpu_cache is not None
      self._active_gpu_cache.gather_step_into(
        gidx,
        self._env.scene.env_origins[:, None, :2],
        out_joint_pos=self._cur_joint_pos,
        out_joint_vel=self._cur_joint_vel,
        out_body_pos_w=self._cur_body_pos_w,
        out_body_quat_w=self._cur_body_quat_w,
        out_body_lin_vel_w=self._cur_body_lin_vel_w,
        out_body_ang_vel_w=self._cur_body_ang_vel_w,
      )
      return

    bank = self.active_bank
    jp = bank.gather(bank.joint_pos, gidx, self.device)[
      :, self._bank_to_entity_jidx_gpu
    ]
    jv = bank.gather(bank.joint_vel, gidx, self.device)[
      :, self._bank_to_entity_jidx_gpu
    ]
    bp = bank.gather(bank.body_pos_w, gidx, self.device)
    bq = bank.gather(bank.body_quat_w, gidx, self.device)
    blv = bank.gather(bank.body_lin_vel_w, gidx, self.device)
    bav = bank.gather(bank.body_ang_vel_w, gidx, self.device)

    self._cur_joint_pos.copy_(jp)
    self._cur_joint_vel.copy_(jv)
    self._cur_body_pos_w.copy_(bp)
    self._cur_body_pos_w[..., :2] += self._env.scene.env_origins[:, None, :2]
    self._cur_body_quat_w.copy_(bq)
    self._cur_body_lin_vel_w.copy_(blv)
    self._cur_body_ang_vel_w.copy_(bav)

  def _gather_future_tensor(self, field_name: str, gidx: torch.Tensor) -> torch.Tensor:
    if self.using_gpu_cache:
      assert self._active_gpu_cache is not None
      flat = gidx.reshape(-1)
      gathered = self._active_gpu_cache.gather_field(field_name, flat)
      return gathered.view(*gidx.shape, *gathered.shape[1:])
    src = getattr(self.active_bank, field_name)
    return self.active_bank.gather(src, gidx, self.device)

  # L3: Step-cached robot anchor quaternion inverse & heading inverse.
  def get_robot_anchor_quat_inv(self) -> torch.Tensor:
    q_inv = self._step_obs_cache.get("robot_anchor_quat_inv")
    if q_inv is None:
      q_inv = quat_inv(self.robot_anchor_quat_w)
      self._step_obs_cache["robot_anchor_quat_inv"] = q_inv
    return q_inv  # type: ignore[return-value]

  def get_robot_heading_quat_inv(self) -> torch.Tensor:
    h_inv = self._step_obs_cache.get("robot_heading_quat_inv")
    if h_inv is None:
      h_inv = calc_heading_quat_inv(self.robot_anchor_quat_w)
      self._step_obs_cache["robot_heading_quat_inv"] = h_inv
    return h_inv  # type: ignore[return-value]

  def _get_or_build_union_obs_cache(self) -> dict[str, torch.Tensor]:
    """Compute all shared future task obs ONCE over the 9 unique union frames."""
    ucache = self._step_obs_cache.get("union")
    if ucache is not None:
      return ucache  # type: ignore[return-value]

    gidx, frame_offsets = self._global_time_indices_from_tensor(
      self._union_idx_tensor, has_neg=True
    )
    bp = self._gather_future_tensor("body_pos_w", gidx)
    bq = self._gather_future_tensor("body_quat_w", gidx)
    time_offsets = (
      frame_offsets.to(device=self.device, dtype=torch.float32) * self._env.step_dt
    ).unsqueeze(-1)

    q_inv_base = self.get_robot_anchor_quat_inv()
    union_fn = _get_union_task_obs_fn(torch.device(self.device))
    target_pos, target_pos_rel, target_rot, target_rot_rel = union_fn(
      bp,
      bq,
      self._env.scene.env_origins[:, :2],
      self.robot_anchor_pos_w,
      self.robot_anchor_quat_w,
      self.robot_body_pos_w,
      self.robot_body_quat_w,
      q_inv_base,
    )

    ucache = {
      "global_indices": gidx,
      "time_offsets": time_offsets,
      "target_pos": target_pos,
      "target_pos_rel": target_pos_rel,
      "target_rot": target_rot,
      "target_rot_rel": target_rot_rel,
    }
    self._step_obs_cache["union"] = ucache
    return ucache

  def get_dedup_task_obs(
    self, future_idx: Sequence[int], field_name: str
  ) -> torch.Tensor | None:
    """Return deduplicated task obs slice if ``future_idx`` is a subset of the 9-frame union."""
    key = tuple(future_idx)
    if not all(v in _DEFAULT_UNION_POS for v in key):
      return None
    ucache = self._get_or_build_union_obs_cache()
    sub_idx = self._subset_idx_cache.get(key)
    if sub_idx is None:
      sub_idx = torch.tensor(
        [_DEFAULT_UNION_POS[v] for v in key], dtype=torch.long, device=self.device
      )
      self._subset_idx_cache[key] = sub_idx

    if field_name in ucache:
      return torch.index_select(ucache[field_name], 1, sub_idx)

    # Velocity fields are only needed by the critic subset; reuse union global_indices slice!
    if field_name in ("target_vel_rel", "target_ang_vel_rel"):
      vel_key = (field_name, key)
      cached_v = self._step_obs_cache.get(vel_key)
      if cached_v is not None:
        return cached_v  # type: ignore[return-value]
      gidx_u = ucache["global_indices"]
      idx_for_gidx = sub_idx if gidx_u.device == sub_idx.device else sub_idx.cpu()
      gidx_sub = torch.index_select(gidx_u, 1, idx_for_gidx)
      nf = len(key)
      nb = len(self.cfg.body_names)
      q_inv = self.get_robot_anchor_quat_inv()[:, None, None, :].expand(-1, nf, nb, -1)
      if field_name == "target_vel_rel":
        bv = self._gather_future_tensor("body_lin_vel_w", gidx_sub)
        out = quat_apply(q_inv, bv - self.robot_body_lin_vel_w[:, None, :, :]).reshape(
          self.num_envs, nf, -1
        )
      else:
        bav = self._gather_future_tensor("body_ang_vel_w", gidx_sub)
        out = quat_apply(q_inv, bav - self.robot_body_ang_vel_w[:, None, :, :]).reshape(
          self.num_envs, nf, -1
        )
      self._step_obs_cache[vel_key] = out
      return out
    return None

  def _get_future_cache(self, future_idx: Sequence[int]) -> dict[str, torch.Tensor]:
    key = tuple(future_idx)
    cache = self._future_cache.get(key)
    if cache is None:
      gidx, offsets = self._global_time_indices_manual(future_idx)
      cache = {"global_indices": gidx, "frame_offsets": offsets}
      self._future_cache[key] = cache
    return cache

  def body_pos_w_future_manual(self, future_idx: Sequence[int]) -> torch.Tensor:
    cache = self._get_future_cache(future_idx)
    if "body_pos_w" not in cache:
      bp = self._gather_future_tensor("body_pos_w", cache["global_indices"])
      bp[..., :2].add_(self._env.scene.env_origins[:, None, None, :2])
      cache["body_pos_w"] = bp
    return cache["body_pos_w"]

  def body_quat_w_future_manual(self, future_idx: Sequence[int]) -> torch.Tensor:
    cache = self._get_future_cache(future_idx)
    if "body_quat_w" not in cache:
      cache["body_quat_w"] = self._gather_future_tensor(
        "body_quat_w", cache["global_indices"]
      )
    return cache["body_quat_w"]

  def body_lin_vel_w_future_manual(self, future_idx: Sequence[int]) -> torch.Tensor:
    cache = self._get_future_cache(future_idx)
    if "body_lin_vel_w" not in cache:
      cache["body_lin_vel_w"] = self._gather_future_tensor(
        "body_lin_vel_w", cache["global_indices"]
      )
    return cache["body_lin_vel_w"]

  def body_ang_vel_w_future_manual(self, future_idx: Sequence[int]) -> torch.Tensor:
    cache = self._get_future_cache(future_idx)
    if "body_ang_vel_w" not in cache:
      cache["body_ang_vel_w"] = self._gather_future_tensor(
        "body_ang_vel_w", cache["global_indices"]
      )
    return cache["body_ang_vel_w"]

  def time_offsets_future_manual(self, future_idx: Sequence[int]) -> torch.Tensor:
    cache = self._get_future_cache(future_idx)
    if "time_offsets" not in cache:
      offsets = cache["frame_offsets"].to(device=self.device, dtype=torch.float32)
      cache["time_offsets"] = (offsets * self._env.step_dt).unsqueeze(-1)
    return cache["time_offsets"]

  # Reference properties
  @property
  def command(self) -> torch.Tensor:
    return torch.cat([self._cur_joint_pos, self._cur_joint_vel], dim=1)

  @property
  def mode(self) -> torch.Tensor:
    return self._mode

  @property
  def joint_pos(self) -> torch.Tensor:
    return self._cur_joint_pos

  @property
  def joint_vel(self) -> torch.Tensor:
    return self._cur_joint_vel

  @property
  def body_pos_w(self) -> torch.Tensor:
    return self._cur_body_pos_w

  @property
  def body_quat_w(self) -> torch.Tensor:
    return self._cur_body_quat_w

  @property
  def body_lin_vel_w(self) -> torch.Tensor:
    return self._cur_body_lin_vel_w

  @property
  def body_ang_vel_w(self) -> torch.Tensor:
    return self._cur_body_ang_vel_w

  @property
  def anchor_pos_w(self) -> torch.Tensor:
    return self._cur_body_pos_w[:, self.motion_anchor_body_index]

  @property
  def anchor_quat_w(self) -> torch.Tensor:
    return self._cur_body_quat_w[:, self.motion_anchor_body_index]

  @property
  def anchor_lin_vel_w(self) -> torch.Tensor:
    return self._cur_body_lin_vel_w[:, self.motion_anchor_body_index]

  @property
  def anchor_ang_vel_w(self) -> torch.Tensor:
    return self._cur_body_ang_vel_w[:, self.motion_anchor_body_index]

  # Robot simulated properties
  @property
  def robot_joint_pos(self) -> torch.Tensor:
    return self.robot.data.joint_pos

  @property
  def robot_joint_vel(self) -> torch.Tensor:
    return self.robot.data.joint_vel

  @property
  def robot_body_pos_w(self) -> torch.Tensor:
    return self.robot.data.body_link_pos_w[:, self.body_indexes]

  @property
  def robot_body_quat_w(self) -> torch.Tensor:
    return self.robot.data.body_link_quat_w[:, self.body_indexes]

  @property
  def robot_body_lin_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_lin_vel_w[:, self.body_indexes]

  @property
  def robot_body_ang_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_ang_vel_w[:, self.body_indexes]

  @property
  def robot_anchor_pos_w(self) -> torch.Tensor:
    return self.robot.data.body_link_pos_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_quat_w(self) -> torch.Tensor:
    return self.robot.data.body_link_quat_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_lin_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_lin_vel_w[:, self.robot_anchor_body_index]

  @property
  def robot_anchor_ang_vel_w(self) -> torch.Tensor:
    return self.robot.data.body_link_ang_vel_w[:, self.robot_anchor_body_index]

  @property
  def time_totals_active(self) -> torch.Tensor:
    if self.using_gpu_cache:
      assert self._active_gpu_cache is not None
      return self._active_gpu_cache.time_totals
    return self.active_bank.time_totals

  def _update_metrics(self) -> None:
    self.metrics["error_anchor_height"].copy_(
      torch.abs(self.anchor_pos_w[:, 2] - self.robot_anchor_pos_w[:, 2])
    )
    self.metrics["error_anchor_pos"].copy_(
      torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
    )
    self.metrics["error_anchor_rot"].copy_(
      quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
    )
    self.metrics["error_anchor_lin_vel"].copy_(
      torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
    )
    self.metrics["error_anchor_ang_vel"].copy_(
      torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)
    )

    body_err_g = torch.norm(self.body_pos_w - self.robot_body_pos_w, dim=-1).mean(
      dim=-1
    )
    self.metrics["error_body_pos_g"].copy_(body_err_g)
    self.metrics["error_body_pos"].copy_(body_err_g)

    rel_ref = self.body_pos_w - self.anchor_pos_w[:, None, :]
    rel_rob = self.robot_body_pos_w - self.robot_anchor_pos_w[:, None, :]
    self.metrics["error_body_pos_relative"].copy_(
      torch.norm(rel_ref - rel_rob, dim=-1).mean(dim=-1)
    )

    self.metrics["error_body_rot"].copy_(
      quat_error_magnitude(self.body_quat_w, self.robot_body_quat_w).mean(dim=-1)
    )
    q_ref_rel = quat_mul(
      quat_inv(self.anchor_quat_w)[:, None, :].expand_as(self.body_quat_w),
      self.body_quat_w,
    )
    q_rob_rel = quat_mul(
      quat_inv(self.robot_anchor_quat_w)[:, None, :].expand_as(self.robot_body_quat_w),
      self.robot_body_quat_w,
    )
    self.metrics["error_body_rot_relative"].copy_(
      quat_error_magnitude(q_ref_rel, q_rob_rel).mean(dim=-1)
    )
    self.metrics["error_joint_pos"].copy_(
      torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
    )
    self.metrics["error_joint_vel"].copy_(
      torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)
    )

  # ---- Tier 1 EnvFullStepGraph branchless CUDA-Graph-safe methods ----
  def _resample_command_masked(self, mask: torch.Tensor) -> None:
    """Branchless CUDA-Graph-safe command resample (zero CPU sync / nonzero)."""
    assert self.using_gpu_cache and self._active_gpu_cache is not None
    cache = self._active_gpu_cache
    m1 = mask.to(device=self.device, dtype=torch.bool)
    m2 = m1.unsqueeze(-1)

    # Record failures for global adaptive sampling before overwriting motion_ids.
    if not self.is_evaluating and hasattr(self._env, "termination_manager"):
      failed_mask = m1 & self._env.termination_manager.terminated
      old_gids = cache.global_motion_ids[self.motion_ids]
      self._fail_counts.index_add_(0, old_gids, failed_mask.to(dtype=torch.float32))

    if self.is_evaluating:
      n_avail = (
        cache.bank.num_motions
        if cache.is_full_bank
        else max(cache._half_clip_counts[cache._active_half], 1)
      )
      base = 0 if cache.is_full_bank else cache._active_half * cache.half_clips_cap
      new_mids = base + (
        torch.arange(self.num_envs, dtype=torch.long, device=self.device) % n_avail
      )
      new_ts = torch.zeros_like(self.time_steps)
    else:
      new_mids = torch.multinomial(
        cache.sampling_weights, num_samples=self.num_envs, replacement=True
      )
      lengths = cache.time_totals[new_mids]
      max_start = torch.clamp(lengths - 2, min=1)
      new_ts = (
        torch.rand(self.num_envs, device=self.device) * max_start.float()
      ).long()
      new_gids = cache.global_motion_ids[new_mids]
      self._visit_counts.index_add_(0, new_gids, m1.to(dtype=torch.float32))

    torch.where(m1, new_mids, self.motion_ids, out=self.motion_ids)
    torch.where(m1, new_ts, self.time_steps, out=self.time_steps)
    self._resample_modes_masked(m1)

    new_rand_ts = torch.randint(
      low=self.cfg.rand_timestep_range[0],
      high=self.cfg.rand_timestep_range[1],
      size=(self.num_envs, 1),
      dtype=torch.long,
      device=self.device,
    )
    torch.where(m2, new_rand_ts, self._rand_timestep, out=self._rand_timestep)
    self._refresh_current_step_gpu()

    root_pos = self.anchor_pos_w.clone()
    root_ori = self.anchor_quat_w.clone()
    root_lin_vel = self.anchor_lin_vel_w.clone()
    root_ang_vel = self.anchor_ang_vel_w.clone()
    joint_pos = self.joint_pos.clone()
    joint_vel = self.joint_vel.clone()

    if not self.is_evaluating:
      rand_pose = sample_uniform(
        self._pose_ranges[:, 0],
        self._pose_ranges[:, 1],
        (self.num_envs, 6),
        device=self.device,
      )
      root_pos.add_(rand_pose[:, 0:3])
      orient_delta = quat_from_euler_xyz(
        rand_pose[:, 3], rand_pose[:, 4], rand_pose[:, 5]
      )
      root_ori = quat_mul(orient_delta, root_ori)

      rand_vel = sample_uniform(
        self._vel_ranges[:, 0],
        self._vel_ranges[:, 1],
        (self.num_envs, 6),
        device=self.device,
      )
      root_lin_vel.add_(rand_vel[:, 0:3])
      root_ang_vel.add_(rand_vel[:, 3:6])

      lo, hi = self.cfg.joint_position_range
      joint_pos.add_(sample_uniform(lo, hi, joint_pos.shape, device=self.device))
      soft_limits = self.robot.data.soft_joint_pos_limits
      joint_pos = torch.clamp(joint_pos, soft_limits[:, :, 0], soft_limits[:, :, 1])

    root_state = torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1)
    cur_jpos = self.robot.data.joint_pos
    cur_jvel = self.robot.data.joint_vel
    self.robot.write_joint_state_to_sim(
      torch.where(m2, joint_pos, cur_jpos),
      torch.where(m2, joint_vel, cur_jvel),
    )
    self.robot.write_root_state_to_sim_masked(root_state, m1)
    self.robot.reset_masked(m1)

  def pre_forward_wraparound_masked(self, reset_mask: torch.Tensor) -> torch.Tensor:
    """Fold clip wraparound resamples BEFORE the single post-step sim.forward()."""
    not_reset = ~reset_mask.to(device=self.device, dtype=torch.bool)
    next_steps = self.time_steps + not_reset.to(dtype=self.time_steps.dtype)
    wrap_mask = not_reset & (next_steps >= self.time_totals_active[self.motion_ids])
    self._wrap_mask_buf.copy_(wrap_mask)
    return wrap_mask

  def compute_masked(self, dt: float | torch.Tensor) -> None:
    """Branchless CUDA-Graph-safe command advance (wraparound already folded)."""
    self._update_metrics()
    self.time_left.sub_(dt)
    if isinstance(dt, torch.Tensor):
      advance_mask = (dt > 0.0) & (~self._wrap_mask_buf)
    else:
      advance_mask = (
        ~self._wrap_mask_buf
        if float(dt) > 0.0
        else torch.zeros_like(self._wrap_mask_buf)
      )
    self.time_steps.add_(advance_mask.to(dtype=self.time_steps.dtype))
    self._wrap_mask_buf.fill_(False)
    self.time_steps.copy_(
      self.time_steps.minimum(self.time_totals_active[self.motion_ids] - 1)
    )
    if self.cfg.resampling_time_range[0] < 1.0e8:
      self._resample_masked(self.time_left <= 0.0)
    self._refresh_current_step_gpu()

  # ---- Non-graphed eager path (CPU memmap & reset() & strict_rng_parity) ----
  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
      return
    env_ids_dev = env_ids.to(device=self.device)
    if self.using_gpu_cache:
      assert self._active_gpu_cache is not None
      if not self.is_evaluating and hasattr(self._env, "termination_manager"):
        terminated = self._env.termination_manager.terminated[env_ids_dev]
        old_gids = self._active_gpu_cache.global_motion_ids[
          self.motion_ids[env_ids_dev]
        ]
        self._fail_counts.index_add_(0, old_gids, terminated.to(dtype=torch.float32))
      self._sample_motion_ids(env_ids_dev)
      self._resample_modes(env_ids_dev)
      self._rand_timestep[env_ids_dev] = torch.randint(
        low=self.cfg.rand_timestep_range[0],
        high=self.cfg.rand_timestep_range[1],
        size=(len(env_ids_dev), 1),
        dtype=torch.long,
        device=self.device,
      )
    else:
      env_ids_cpu = env_ids.detach().cpu()
      if not self.is_evaluating and hasattr(self._env, "termination_manager"):
        terminated = (
          self._env.termination_manager.terminated[env_ids_dev].detach().cpu()
        )
        failed_mids = self.motion_ids[env_ids_cpu][terminated]
        if len(failed_mids) > 0:
          self._fail_counts.scatter_add_(
            0, failed_mids, torch.ones(len(failed_mids), dtype=torch.float32)
          )
      self._sample_motion_ids(env_ids_cpu)
      self._resample_modes(env_ids_dev)
      self._rand_timestep[env_ids_cpu] = torch.randint(
        low=self.cfg.rand_timestep_range[0],
        high=self.cfg.rand_timestep_range[1],
        size=(len(env_ids_cpu), 1),
        dtype=torch.long,
      )
    self._refresh_current_step_gpu()

    root_pos = self.anchor_pos_w[env_ids_dev].clone()
    root_ori = self.anchor_quat_w[env_ids_dev].clone()
    root_lin_vel = self.anchor_lin_vel_w[env_ids_dev].clone()
    root_ang_vel = self.anchor_ang_vel_w[env_ids_dev].clone()
    joint_pos = self.joint_pos[env_ids_dev].clone()
    joint_vel = self.joint_vel[env_ids_dev].clone()

    if not self.is_evaluating:
      rand_pose = sample_uniform(
        self._pose_ranges[:, 0],
        self._pose_ranges[:, 1],
        (len(env_ids_dev), 6),
        device=self.device,
      )
      root_pos += rand_pose[:, 0:3]
      orient_delta = quat_from_euler_xyz(
        rand_pose[:, 3], rand_pose[:, 4], rand_pose[:, 5]
      )
      root_ori = quat_mul(orient_delta, root_ori)

      rand_vel = sample_uniform(
        self._vel_ranges[:, 0],
        self._vel_ranges[:, 1],
        (len(env_ids_dev), 6),
        device=self.device,
      )
      root_lin_vel += rand_vel[:, 0:3]
      root_ang_vel += rand_vel[:, 3:6]

      lo, hi = self.cfg.joint_position_range
      joint_pos += sample_uniform(lo, hi, joint_pos.shape, device=self.device)
      soft_limits = self.robot.data.soft_joint_pos_limits[env_ids_dev]
      joint_pos = torch.clamp(joint_pos, soft_limits[:, :, 0], soft_limits[:, :, 1])

    root_state = torch.cat([root_pos, root_ori, root_lin_vel, root_ang_vel], dim=-1)
    self.robot.write_root_state_to_sim(root_state, env_ids=env_ids_dev)
    self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids_dev)

  def compute(
    self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None
  ) -> None:
    self._last_compute_dt = dt
    super().compute(dt, env_ids)

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    if env_ids is None:
      dt = self._last_compute_dt
      if isinstance(dt, torch.Tensor):
        step_inc = (dt > 0.0).to(
          device=self.time_steps.device, dtype=self.time_steps.dtype
        )
        self.time_steps.add_(step_inc)
      elif float(dt) > 0.0:
        self.time_steps.add_(1)
      env_ids_over = torch.where(
        self.time_steps >= self.time_totals_active[self.motion_ids]
      )[0]
      if len(env_ids_over) > 0:
        self._resample_command(env_ids_over.to(self.device))
        # Ensure MuJoCo kinematics reflect newly written wraparound root/joint states.
        self._env.scene.write_data_to_sim()
        self._env.sim.forward()
    self._refresh_current_step_gpu()
