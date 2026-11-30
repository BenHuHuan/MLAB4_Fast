"""Zero-copy CPU MemmapBank + Blackwell-native GPU Motion Bank Cache for ScaleBFM.

Components:
  1. ``MotionMemmapBank``: Zero-copy OS-paged memmap reader over arbitrary-sized
     motion banks (e.g., 97.41 GiB / 319,516 Tiangong 3 clips). Uses a race-free
     2-slot CUDA-event-synchronized pinned staging ring per tensor to prevent
     async H2D DMA overwrites.
  2. ``GpuMotionBankCache``: Auto-sized GPU-resident clip bank with static
     fixed-capacity buffers (invariant ``data_ptr()`` for zero-recapture CUDA
     Graphs) and zero-disruption 2-bank ping-pong async PCIe rotation hidden
     behind PPO ``update()``.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _auto_gpu_cache_budget_bytes(
  device: torch.device,
  bank_bytes: int,
  *,
  max_vram_bytes: int | None = None,
  vram_fraction: float = 0.20,
) -> int:
  """Select a safe GPU cache budget from free VRAM across PRO 6000 (96 GB) down to T4 (15 GB)."""
  if max_vram_bytes is not None:
    return max(0, min(int(max_vram_bytes), int(bank_bytes)))
  if device.type != "cuda" or not torch.cuda.is_available():
    return 0
  free_bytes, total_bytes = torch.cuda.mem_get_info(device)
  # Cap conservatively on small-VRAM GPUs (e.g. Colab T4 15 GB / L4 24 GB)
  # while leveraging 16 GiB on 96 GB RTX PRO 6000 Blackwell.
  if total_bytes >= 48 * 1024**3:
    hard_cap = 16 * 1024**3
  elif total_bytes >= 20 * 1024**3:
    hard_cap = 2 * 1024**3
  else:
    hard_cap = 768 * 1024**2
  # Always leave at least 4 GiB (or 40% of free VRAM on tiny GPUs) for model + MuJoCo + storage.
  reserve = min(4 * 1024**3, int(free_bytes * 0.40))
  avail = max(0, free_bytes - reserve)
  budget = min(int(avail * float(vram_fraction)), hard_cap)
  if bank_bytes <= avail and bank_bytes <= hard_cap:
    # Entire bank fits comfortably (e.g., 354 MiB test bank or synthetic CI bank).
    return int(bank_bytes)
  return max(0, min(budget, int(bank_bytes)))


class MotionMemmapBank:
  """Zero-copy read-only memmap bank backed by contiguous flat float32 binaries."""

  def __init__(self, bank_dir: str | Path):
    self.bank_dir = Path(bank_dir)
    meta_path = self.bank_dir / "meta.json"
    if not meta_path.exists():
      raise FileNotFoundError(f"Missing memmap metadata: {meta_path}")
    self.meta = json.loads(meta_path.read_text())
    self.num_motions: int = int(self.meta["num_motions"])
    self.num_frames: int = int(self.meta["num_frames"])
    self.num_joints: int = int(self.meta["num_joints"])
    self.num_bodies: int = int(self.meta["num_bodies"])
    self.joint_names: list[str] = list(self.meta["joint_names"])
    self.body_names: list[str] = list(self.meta["body_names"])
    self.fps: float = float(self.meta.get("fps", 50.0))

    self.clip_names: list[str] = list(self.meta.get("clip_names", []))
    if "offsets" in self.meta and "lengths" in self.meta:
      self.time_offsets = torch.tensor(self.meta["offsets"], dtype=torch.long)
      self.time_totals = torch.tensor(self.meta["lengths"], dtype=torch.long)
    else:
      self.time_offsets = torch.from_numpy(
        np.load(self.bank_dir / "time_offsets.npy").astype(np.int64, copy=False)
      )
      self.time_totals = torch.from_numpy(
        np.load(self.bank_dir / "time_totals.npy").astype(np.int64, copy=False)
      )

    self._mm_joint_pos = np.memmap(
      self.bank_dir / "joint_pos.bin",
      dtype=np.float32,
      mode="r",
      shape=(self.num_frames, self.num_joints),
    )
    self._mm_joint_vel = np.memmap(
      self.bank_dir / "joint_vel.bin",
      dtype=np.float32,
      mode="r",
      shape=(self.num_frames, self.num_joints),
    )
    self._mm_body_pos_w = np.memmap(
      self.bank_dir / "body_pos_w.bin",
      dtype=np.float32,
      mode="r",
      shape=(self.num_frames, self.num_bodies, 3),
    )
    self._mm_body_quat_w = np.memmap(
      self.bank_dir / "body_quat_w.bin",
      dtype=np.float32,
      mode="r",
      shape=(self.num_frames, self.num_bodies, 4),
    )
    self._mm_body_lin_vel_w = np.memmap(
      self.bank_dir / "body_lin_vel_w.bin",
      dtype=np.float32,
      mode="r",
      shape=(self.num_frames, self.num_bodies, 3),
    )
    self._mm_body_ang_vel_w = np.memmap(
      self.bank_dir / "body_ang_vel_w.bin",
      dtype=np.float32,
      mode="r",
      shape=(self.num_frames, self.num_bodies, 3),
    )

    self.joint_pos = torch.from_numpy(self._mm_joint_pos)
    self.joint_vel = torch.from_numpy(self._mm_joint_vel)
    self.body_pos_w = torch.from_numpy(self._mm_body_pos_w)
    self.body_quat_w = torch.from_numpy(self._mm_body_quat_w)
    self.body_lin_vel_w = torch.from_numpy(self._mm_body_lin_vel_w)
    self.body_ang_vel_w = torch.from_numpy(self._mm_body_ang_vel_w)

    # Race-free 2-slot CUDA-event-synchronized pinned staging ring per (tensor_id, shape, dtype).
    self._pin_rings: dict[
      tuple[int, tuple[int, ...], torch.dtype],
      dict[str, Any],
    ] = {}

  @property
  def bytes_per_frame(self) -> int:
    # 2 * num_joints (pos, vel) + (3 + 4 + 3 + 3) * num_bodies, all float32.
    return (2 * self.num_joints + 13 * self.num_bodies) * 4

  @property
  def total_bytes(self) -> int:
    return self.num_frames * self.bytes_per_frame

  def gather(
    self,
    tensor: torch.Tensor,
    global_indices: torch.Tensor,
    device: torch.device | str,
  ) -> torch.Tensor:
    """Gather rows from CPU memmap tensor to ``device`` with zero async DMA races."""
    flat = global_indices.reshape(-1)
    if flat.device.type != "cpu":
      flat = flat.cpu()
    out_shape = (flat.numel(), *tensor.shape[1:])
    dev = torch.device(device)
    if dev.type == "cuda":
      key = (id(tensor), out_shape, tensor.dtype)
      ring = self._pin_rings.get(key)
      if ring is None:
        ring = {
          "bufs": [
            torch.empty(out_shape, dtype=tensor.dtype, pin_memory=True),
            torch.empty(out_shape, dtype=tensor.dtype, pin_memory=True),
          ],
          "events": [None, None],
          "idx": 0,
        }
        self._pin_rings[key] = ring
      slot = ring["idx"]
      ring["idx"] = slot ^ 1
      prev_evt: torch.cuda.Event | None = ring["events"][slot]
      if prev_evt is not None:
        # Ensure previous async H2D DMA from this pinned slot completed before overwriting.
        prev_evt.synchronize()
      buf = ring["bufs"][slot]
      torch.index_select(tensor, 0, flat, out=buf)
      out_gpu = buf.view(*global_indices.shape, *tensor.shape[1:]).to(
        device=dev, non_blocking=True
      )
      evt = torch.cuda.Event()
      evt.record(torch.cuda.current_stream(dev))
      ring["events"][slot] = evt
      return out_gpu
    out = tensor.index_select(0, flat).view(*global_indices.shape, *tensor.shape[1:])
    return out.to(device=dev)


class GpuMotionBankCache:
  """GPU-resident motion clip bank with invariant ``data_ptr()`` and 2-bank async rotation.

  - If the entire ``MotionMemmapBank`` fits in ``max_vram_bytes`` (auto-sized from
    free VRAM), 100% of clips are loaded once onto GPU (``is_full_bank=True``).
  - Otherwise, allocates 2 equal static GPU half-banks (ping-pong):
      * Active half serves new episode resets via ``sampling_weights`` (CUDA-Graph safe).
      * Inactive half can be refilled asynchronously on a background thread + dedicated
        CUDA copy stream while PPO ``update()`` executes, and swapped in once no active
        env references the inactive half — zero mid-episode disruption and zero
        CUDA Graph recaptures!
  """

  def __init__(
    self,
    bank: MotionMemmapBank,
    device: torch.device | str,
    *,
    bank_to_entity_jidx: torch.Tensor | None = None,
    max_vram_bytes: int | None = None,
    vram_fraction: float = 0.20,
    seed: int = 0,
    chunk_clips: int = 128,
  ) -> None:
    self.bank = bank
    self.device = torch.device(device)
    if self.device.type != "cuda":
      raise ValueError("GpuMotionBankCache requires a CUDA device")

    self._jidx_np: np.ndarray | None = None
    if bank_to_entity_jidx is not None:
      jidx_list = bank_to_entity_jidx.detach().cpu().tolist()
      if jidx_list != list(range(bank.num_joints)):
        self._jidx_np = np.asarray(jidx_list, dtype=np.int64)
    self.num_joints = (
      int(len(self._jidx_np)) if self._jidx_np is not None else bank.num_joints
    )
    self.num_bodies = bank.num_bodies
    self._chunk_clips = max(1, int(chunk_clips))
    self._rng = np.random.default_rng(int(seed))
    self._bank_offsets_np = bank.time_offsets.numpy()
    self._bank_totals_np = bank.time_totals.numpy()

    budget = _auto_gpu_cache_budget_bytes(
      self.device,
      bank.total_bytes,
      max_vram_bytes=max_vram_bytes,
      vram_fraction=vram_fraction,
    )
    self.budget_bytes = budget
    min_frames = max(int(self._bank_totals_np.max()), 1)
    min_needed = min_frames * bank.bytes_per_frame
    if budget < min_needed:
      raise MemoryError(
        f"GpuMotionBankCache budget ({budget} B) smaller than single longest clip ({min_needed} B)"
      )

    if budget >= bank.total_bytes:
      self.is_full_bank = True
      self.half_frames = bank.num_frames
      self.total_cap_frames = bank.num_frames
      self.half_clips_cap = bank.num_motions
      self.total_clips_cap = bank.num_motions
    else:
      self.is_full_bank = False
      # Need at least 2x max single clip length for 2-bank ping-pong.
      total_frames_cap = max(budget // bank.bytes_per_frame, 2 * min_frames)
      self.half_frames = max(total_frames_cap // 2, min_frames)
      self.total_cap_frames = 2 * self.half_frames
      avg_clip_len = max(float(bank.num_frames) / max(bank.num_motions, 1), 16.0)
      est_clips = int(self.half_frames / max(avg_clip_len * 0.5, 8.0)) + 256
      self.half_clips_cap = min(bank.num_motions, max(est_clips, 64))
      self.total_clips_cap = 2 * self.half_clips_cap

    # Allocate static GPU tensors once (invariant data_ptr() for EnvFullStepGraph!).
    self.joint_pos = torch.zeros(
      (self.total_cap_frames, self.num_joints), device=self.device, dtype=torch.float32
    )
    self.joint_vel = torch.zeros(
      (self.total_cap_frames, self.num_joints), device=self.device, dtype=torch.float32
    )
    self.body_pos_w = torch.zeros(
      (self.total_cap_frames, self.num_bodies, 3),
      device=self.device,
      dtype=torch.float32,
    )
    self.body_quat_w = torch.zeros(
      (self.total_cap_frames, self.num_bodies, 4),
      device=self.device,
      dtype=torch.float32,
    )
    self.body_quat_w[..., 0] = 1.0
    self.body_lin_vel_w = torch.zeros(
      (self.total_cap_frames, self.num_bodies, 3),
      device=self.device,
      dtype=torch.float32,
    )
    self.body_ang_vel_w = torch.zeros(
      (self.total_cap_frames, self.num_bodies, 3),
      device=self.device,
      dtype=torch.float32,
    )

    self.time_offsets = torch.zeros(
      (self.total_clips_cap,), device=self.device, dtype=torch.long
    )
    self.time_totals = torch.ones(
      (self.total_clips_cap,), device=self.device, dtype=torch.long
    )
    self.global_motion_ids = torch.zeros(
      (self.total_clips_cap,), device=self.device, dtype=torch.long
    )
    self.sampling_weights = torch.zeros(
      (self.total_clips_cap,), device=self.device, dtype=torch.float32
    )

    self._active_half: int = 0
    self._half_clip_counts: list[int] = [0, 0]
    self._half_global_ids: list[np.ndarray] = [
      np.empty(0, dtype=np.int64),
      np.empty(0, dtype=np.int64),
    ]
    self._copy_stream = torch.cuda.Stream(device=self.device)
    self._prefetch_lock = threading.Lock()
    self._prefetch_thread: threading.Thread | None = None
    self._prefetch_ready_half: int | None = None
    self._prefetch_event: torch.cuda.Event | None = None
    self._prefetch_error: BaseException | None = None
    self.rotations_completed: int = 0

    if self.is_full_bank:
      self._load_full_bank_sync()
    else:
      self._load_half_sync(0, sampling_probs=None)
      self._activate_half(0, sampling_probs=None)

  @property
  def resident_bytes(self) -> int:
    return self.total_cap_frames * self.bank.bytes_per_frame

  def _load_full_bank_sync(self) -> None:
    jp = self.bank.joint_pos
    jv = self.bank.joint_vel
    if self._jidx_np is not None:
      jidx = torch.as_tensor(self._jidx_np, dtype=torch.long)
      jp = jp[:, jidx]
      jv = jv[:, jidx]
    self.joint_pos.copy_(jp)
    self.joint_vel.copy_(jv)
    self.body_pos_w.copy_(self.bank.body_pos_w)
    self.body_quat_w.copy_(self.bank.body_quat_w)
    self.body_lin_vel_w.copy_(self.bank.body_lin_vel_w)
    self.body_ang_vel_w.copy_(self.bank.body_ang_vel_w)
    self.time_offsets.copy_(self.bank.time_offsets)
    self.time_totals.copy_(self.bank.time_totals)
    self.global_motion_ids.copy_(torch.arange(self.bank.num_motions, dtype=torch.long))
    self.sampling_weights.fill_(1.0)
    self._half_clip_counts[0] = self.bank.num_motions
    self._half_global_ids[0] = np.arange(self.bank.num_motions, dtype=np.int64)

  def _select_shard_clips(
    self, sampling_probs: torch.Tensor | None
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Pick a diverse, sequential-I/O-friendly shard fitting inside ``half_frames``."""
    num_m = self.bank.num_motions
    totals = self._bank_totals_np
    chunk = min(self._chunk_clips, num_m)
    num_chunks = (num_m + chunk - 1) // chunk

    if sampling_probs is not None and len(sampling_probs) == num_m:
      probs_np = sampling_probs.detach().cpu().numpy().astype(np.float64, copy=False)
      chunk_w = np.empty(num_chunks, dtype=np.float64)
      for c in range(num_chunks):
        lo = c * chunk
        hi = min(lo + chunk, num_m)
        chunk_w[c] = float(probs_np[lo:hi].sum())
      pos_idx = np.flatnonzero(chunk_w > 0.0)
      w_sum = float(chunk_w[pos_idx].sum()) if len(pos_idx) > 0 else 0.0
      if len(pos_idx) > 0 and w_sum > 0.0 and np.isfinite(w_sum):
        chunk_p = chunk_w[pos_idx] / w_sum
        chunk_order = self._rng.choice(
          pos_idx, size=len(pos_idx), replace=False, p=chunk_p
        )
      else:
        chunk_order = self._rng.permutation(num_chunks)
    else:
      chunk_order = self._rng.permutation(num_chunks)

    selected_chunks: list[tuple[int, int]] = []
    frame_sum = 0
    clip_sum = 0
    for c in chunk_order:
      lo = int(c) * chunk
      hi = min(lo + chunk, num_m)
      c_len = hi - lo
      c_frames = int(totals[lo:hi].sum())
      if (
        clip_sum + c_len <= self.half_clips_cap
        and frame_sum + c_frames <= self.half_frames
      ):
        selected_chunks.append((lo, hi))
        frame_sum += c_frames
        clip_sum += c_len
      else:
        # Try packing individual clips from this chunk to fill remaining headroom.
        for mid in range(lo, hi):
          fl = int(totals[mid])
          if clip_sum + 1 <= self.half_clips_cap and frame_sum + fl <= self.half_frames:
            selected_chunks.append((mid, mid + 1))
            frame_sum += fl
            clip_sum += 1
        if frame_sum >= int(self.half_frames * 0.95) or clip_sum >= self.half_clips_cap:
          break

    if clip_sum == 0:
      # Fallback: load clip 0 (guaranteed <= half_frames).
      selected_chunks = [(0, 1)]
      clip_sum = 1
      frame_sum = int(totals[0])

    gids = np.empty(clip_sum, dtype=np.int64)
    local_offs = np.empty(clip_sum, dtype=np.int64)
    local_tots = np.empty(clip_sum, dtype=np.int64)
    cursor_c = 0
    cursor_f = 0
    for lo, hi in selected_chunks:
      n = hi - lo
      gids[cursor_c : cursor_c + n] = np.arange(lo, hi, dtype=np.int64)
      tots_slice = totals[lo:hi]
      local_tots[cursor_c : cursor_c + n] = tots_slice
      csum = np.cumsum(tots_slice)
      local_offs[cursor_c : cursor_c + n] = cursor_f + csum - tots_slice
      cursor_c += n
      cursor_f += int(csum[-1])
    return gids, local_offs, local_tots, cursor_f

  def _pack_and_copy_half(
    self,
    half: int,
    gids: np.ndarray,
    local_offs: np.ndarray,
    local_tots: np.ndarray,
    total_f: int,
  ) -> None:
    """Pack selected clips into contiguous host staging arrays and copy into GPU ``half``."""
    jp_host = np.empty((total_f, self.num_joints), dtype=np.float32)
    jv_host = np.empty((total_f, self.num_joints), dtype=np.float32)
    bp_host = np.empty((total_f, self.num_bodies, 3), dtype=np.float32)
    bq_host = np.empty((total_f, self.num_bodies, 4), dtype=np.float32)
    blv_host = np.empty((total_f, self.num_bodies, 3), dtype=np.float32)
    bav_host = np.empty((total_f, self.num_bodies, 3), dtype=np.float32)

    # Coalesce contiguous runs of clip IDs into single bulk memmap slices!
    bank_offs = self._bank_offsets_np
    bank_tots = self._bank_totals_np
    n_clips = len(gids)
    i = 0
    dst_f = 0
    while i < n_clips:
      j = i + 1
      while (
        j < n_clips
        and gids[j] == gids[j - 1] + 1
        and bank_offs[gids[j]] == bank_offs[gids[j - 1]] + bank_tots[gids[j - 1]]
      ):
        j += 1
      src_lo = int(bank_offs[gids[i]])
      src_hi = int(bank_offs[gids[j - 1]] + bank_tots[gids[j - 1]])
      span = src_hi - src_lo
      if self._jidx_np is not None:
        jp_host[dst_f : dst_f + span] = self.bank._mm_joint_pos[src_lo:src_hi][
          :, self._jidx_np
        ]
        jv_host[dst_f : dst_f + span] = self.bank._mm_joint_vel[src_lo:src_hi][
          :, self._jidx_np
        ]
      else:
        jp_host[dst_f : dst_f + span] = self.bank._mm_joint_pos[src_lo:src_hi]
        jv_host[dst_f : dst_f + span] = self.bank._mm_joint_vel[src_lo:src_hi]
      bp_host[dst_f : dst_f + span] = self.bank._mm_body_pos_w[src_lo:src_hi]
      bq_host[dst_f : dst_f + span] = self.bank._mm_body_quat_w[src_lo:src_hi]
      blv_host[dst_f : dst_f + span] = self.bank._mm_body_lin_vel_w[src_lo:src_hi]
      bav_host[dst_f : dst_f + span] = self.bank._mm_body_ang_vel_w[src_lo:src_hi]
      dst_f += span
      i = j

    f_base = half * self.half_frames
    c_base = half * self.half_clips_cap
    local_offs_shifted = local_offs + f_base

    with torch.cuda.stream(self._copy_stream):
      self.joint_pos[f_base : f_base + total_f].copy_(
        torch.from_numpy(jp_host), non_blocking=False
      )
      self.joint_vel[f_base : f_base + total_f].copy_(
        torch.from_numpy(jv_host), non_blocking=False
      )
      self.body_pos_w[f_base : f_base + total_f].copy_(
        torch.from_numpy(bp_host), non_blocking=False
      )
      self.body_quat_w[f_base : f_base + total_f].copy_(
        torch.from_numpy(bq_host), non_blocking=False
      )
      self.body_lin_vel_w[f_base : f_base + total_f].copy_(
        torch.from_numpy(blv_host), non_blocking=False
      )
      self.body_ang_vel_w[f_base : f_base + total_f].copy_(
        torch.from_numpy(bav_host), non_blocking=False
      )
      self.time_offsets[c_base : c_base + n_clips].copy_(
        torch.from_numpy(local_offs_shifted), non_blocking=False
      )
      self.time_totals[c_base : c_base + n_clips].copy_(
        torch.from_numpy(local_tots), non_blocking=False
      )
      self.global_motion_ids[c_base : c_base + n_clips].copy_(
        torch.from_numpy(gids), non_blocking=False
      )
      evt = torch.cuda.Event()
      evt.record(self._copy_stream)

    with self._prefetch_lock:
      self._half_clip_counts[half] = n_clips
      self._half_global_ids[half] = gids
      self._prefetch_event = evt
      self._prefetch_ready_half = half

  def _load_half_sync(self, half: int, sampling_probs: torch.Tensor | None) -> None:
    gids, local_offs, local_tots, total_f = self._select_shard_clips(sampling_probs)
    self._pack_and_copy_half(half, gids, local_offs, local_tots, total_f)
    self._copy_stream.synchronize()
    self._prefetch_ready_half = None

  def _activate_half(self, half: int, sampling_probs: torch.Tensor | None) -> None:
    self._active_half = half
    c_base = half * self.half_clips_cap
    n_clips = self._half_clip_counts[half]
    self.sampling_weights.zero_()
    if n_clips > 0:
      if sampling_probs is not None:
        gids_t = torch.from_numpy(self._half_global_ids[half])
        w = sampling_probs[gids_t].to(device=self.device, dtype=torch.float32)
        self.sampling_weights[c_base : c_base + n_clips].copy_(w.clamp_min(1e-6))
      else:
        self.sampling_weights[c_base : c_base + n_clips].fill_(1.0)

  def sync_sampling_weights(self, global_probs: torch.Tensor) -> None:
    """Update GPU sampling weights in-place (preserves CUDA Graph data_ptr())."""
    if self.is_full_bank:
      self.sampling_weights.copy_(
        global_probs.to(device=self.device, dtype=torch.float32).clamp_min(1e-6)
      )
      return
    half = self._active_half
    c_base = half * self.half_clips_cap
    n_clips = self._half_clip_counts[half]
    if n_clips > 0:
      gids_t = torch.from_numpy(self._half_global_ids[half])
      w = (
        global_probs[gids_t].to(device=self.device, dtype=torch.float32).clamp_min(1e-6)
      )
      self.sampling_weights[c_base : c_base + n_clips].copy_(w)

  def start_async_prefetch(
    self,
    active_local_motion_ids: torch.Tensor,
    sampling_probs: torch.Tensor | None = None,
  ) -> bool:
    """Launch background PCIe shard refill into the inactive half if no env uses it."""
    if self.is_full_bank:
      return False
    with self._prefetch_lock:
      if self._prefetch_thread is not None and self._prefetch_thread.is_alive():
        return False
      if self._prefetch_ready_half is not None:
        return False
    inactive = self._active_half ^ 1
    c_lo = inactive * self.half_clips_cap
    c_hi = c_lo + self.half_clips_cap
    in_use = bool(
      ((active_local_motion_ids >= c_lo) & (active_local_motion_ids < c_hi))
      .any()
      .item()
    )
    if in_use:
      return False

    probs_snap = sampling_probs.detach().clone() if sampling_probs is not None else None

    def _worker() -> None:
      try:
        torch.cuda.set_device(self.device)
        gids, local_offs, local_tots, total_f = self._select_shard_clips(probs_snap)
        self._pack_and_copy_half(inactive, gids, local_offs, local_tots, total_f)
      except BaseException as exc:  # pragma: no cover - surfaced on main thread
        with self._prefetch_lock:
          self._prefetch_error = exc

    self._prefetch_thread = threading.Thread(
      target=_worker, name="scalebfm_gpu_bank_prefetch", daemon=True
    )
    self._prefetch_thread.start()
    return True

  def try_swap_prefetched_half(
    self, sampling_probs: torch.Tensor | None = None
  ) -> bool:
    """Atomically activate a completed background shard (zero CUDA Graph recapture)."""
    if self.is_full_bank:
      return False
    with self._prefetch_lock:
      if self._prefetch_error is not None:
        err = self._prefetch_error
        self._prefetch_error = None
        raise err
      ready_half = self._prefetch_ready_half
      evt = self._prefetch_event
      if ready_half is None:
        return False
      self._prefetch_ready_half = None
      self._prefetch_event = None
    if evt is not None:
      torch.cuda.current_stream(self.device).wait_event(evt)
    self._activate_half(ready_half, sampling_probs=sampling_probs)
    self.rotations_completed += 1
    return True

  def wait_prefetch(self) -> None:
    t = self._prefetch_thread
    if t is not None:
      t.join()
      self._prefetch_thread = None
