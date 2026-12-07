"""ScaleBFM on-policy training runner for MLAB4_Fast (L1-L7 Blackwell Acceleration)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as _torch_dist
from torch.utils.tensorboard import SummaryWriter

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.scalebfm.mdp.commands import BfmMotionCommand
from mjlab.tasks.scalebfm.rl.actor_critic_bfm import ActorCriticHumanoidTransformer
from mjlab.tasks.scalebfm.rl.zero_sync_bfm_ppo import ZeroSyncBfmPPO, ZeroSyncBfmPpoCfg
from mjlab.utils.async_io import AsyncCheckpointWorker, BatchedAsyncLogWriter
from mjlab.utils.cpu_runtime import apply_cpu_execution_plan, partition_server_cpus

dist: Any = _torch_dist


def _as_tensor_obs(obs: Any) -> dict[str, torch.Tensor]:
  return cast(dict[str, torch.Tensor], obs)


def _clean_wrapper_key(key: str) -> str:
  """Strip torch.compile (_orig_mod.) and DDP (module.) wrapper prefixes/infixes."""
  cleaned = key.replace("._orig_mod.", ".").replace(".module.", ".")
  for prefix in ("_orig_mod.", "module."):
    if cleaned.startswith(prefix):
      cleaned = cleaned[len(prefix) :]
  return cleaned


def _strip_orig_mod_keys(sd: dict[str, Any]) -> dict[str, Any]:
  return {_clean_wrapper_key(k): v for k, v in sd.items()}


def _adapt_state_dict_for_module(
  module: torch.nn.Module, saved_sd: dict[str, Any]
) -> dict[str, Any]:
  """Match saved state_dict keys to module keys regardless of _orig_mod or DDP module wrappers."""
  clean_saved = _strip_orig_mod_keys(saved_sd)
  target_keys = list(module.state_dict().keys())
  adapted: dict[str, Any] = {}
  for tk in target_keys:
    ck = _clean_wrapper_key(tk)
    if tk in saved_sd:
      adapted[tk] = saved_sd[tk]
    elif ck in clean_saved:
      adapted[tk] = clean_saved[ck]
  return adapted


class WandbSummaryWriter(SummaryWriter):
  """SummaryWriter subclass enabling BatchedAsyncLogWriter background coalesced wandb.log."""

  def _map_path(self, tag: str) -> str:
    return tag


class ScaleBfmRunner:
  def __init__(
    self,
    env: ManagerBasedRlEnv,
    log_dir: Path,
    *,
    model_size: str = "m",
    num_steps_per_env: int = 64,
    max_iterations: int = 50000,
    save_interval: int = 1000,
    eval_interval: int = 200,
    use_wandb: bool = False,
    wandb_project: str = "ScaleBFM-Tiangong3",
    run_name: str = "tiangong3_bfm_m",
    ppo_cfg: ZeroSyncBfmPpoCfg | None = None,
    enable_cpu_optimizations: bool = True,
    enable_env_graph: bool = True,
    use_fused_add_rmsnorm: bool = True,
    fp32_residual_fallback: bool = True,
  ):
    self.env = env
    self.device = env.device
    self.is_distributed = bool(dist.is_available() and dist.is_initialized())
    self.world_size = int(dist.get_world_size()) if self.is_distributed else 1
    self.rank = int(dist.get_rank()) if self.is_distributed else 0
    self.local_rank = int(os.environ.get("LOCAL_RANK", str(self.rank)))
    self.local_world_size = int(
      os.environ.get("LOCAL_WORLD_SIZE", str(self.world_size))
    )
    self.is_main_rank = self.rank == 0

    self.log_dir = Path(log_dir)
    if self.is_main_rank:
      self.log_dir.mkdir(parents=True, exist_ok=True)
    self.num_steps_per_env = num_steps_per_env
    self.max_iterations = max_iterations
    self.save_interval = save_interval
    self.eval_interval = eval_interval
    self.current_iter = 0

    # MLAB4_Fast: O(1) chronological ShiftRegisterBuffer + Tier 1 EnvFullStepGraph (L2).
    if hasattr(self.env, "observation_manager") and hasattr(
      self.env.observation_manager, "enable_shift_register_buffers"
    ):
      self.env.observation_manager.enable_shift_register_buffers()
    if hasattr(self.env, "enable_fp32_step_optimizations"):
      self.step_opt_report = self.env.enable_fp32_step_optimizations(
        mega_graph_mode="env" if enable_env_graph else "off",
        reset_pool_mode="off",
      )
    else:
      self.step_opt_report = {}

    obs_raw, _ = self.env.reset()
    obs = _as_tensor_obs(obs_raw)
    num_actions = int(self.env.action_manager.total_action_dim)

    _ARCH_PRESETS: dict[str, dict[str, Any]] = {
      "s": dict(embedding_dim=128, num_heads=2, ff_dim=128, num_layers=2),
      "m": dict(embedding_dim=256, num_heads=4, ff_dim=256, num_layers=4),
      "l": dict(embedding_dim=256, num_heads=4, ff_dim=256, num_layers=6),
      "xl": dict(embedding_dim=384, num_heads=6, ff_dim=384, num_layers=6),
      "xxl_wide": dict(embedding_dim=512, num_heads=8, ff_dim=512, num_layers=6),
      "xxl_ff2x": dict(embedding_dim=512, num_heads=8, ff_dim=1024, num_layers=6),
      "xxl_8l": dict(
        embedding_dim=512,
        num_heads=8,
        ff_dim=1024,
        num_layers=8,
        critic_embedding_dim=512,
        critic_num_heads=8,
        critic_ff_dim=512,
        critic_num_layers=6,
      ),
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
    key = model_size.lower()
    if key not in _ARCH_PRESETS:
      raise ValueError(
        f"Unknown model_size={model_size!r}; valid: {sorted(_ARCH_PRESETS)}"
      )
    arch = _ARCH_PRESETS[key]
    self.policy = ActorCriticHumanoidTransformer(
      obs,
      num_actions,
      use_fused_add_rmsnorm=use_fused_add_rmsnorm,
      fp32_residual_fallback=fp32_residual_fallback,
      **arch,
    )
    self.alg = ZeroSyncBfmPPO(self.policy, ppo_cfg or ZeroSyncBfmPpoCfg(), self.device)
    self.alg.init_storage(self.env.num_envs, num_steps_per_env, obs, num_actions)
    self._obs = obs

    # MLAB4_Fast: NUMA/P-core CPU isolation + /dev/shm-guarded AsyncCheckpointWorker + BatchedAsyncLogWriter.
    self._async_ckpt: AsyncCheckpointWorker | None = None
    io_cpus: tuple[int, ...] | None = None
    if enable_cpu_optimizations:
      try:
        plan = partition_server_cpus(
          world_size=self.world_size,
          rank=self.rank,
          local_rank=self.local_rank,
          local_world_size=self.local_world_size,
          device=self.device,
        )
        apply_cpu_execution_plan(plan, primary_driver_only=True)
        io_cpus = plan.worker_io_cpu_ids
        if self.is_main_rank:
          self._async_ckpt = AsyncCheckpointWorker(worker_cpu_ids=io_cpus)
      except Exception as e:
        print(f"[WARN] MLAB4_Fast CPU/AsyncIO setup fell back ({e})", flush=True)

    self.wandb_run = None
    if use_wandb and self.is_main_rank:
      try:
        import wandb

        self.wandb_run = wandb.init(
          project=wandb_project,
          name=run_name,
          dir=str(self.log_dir),
          config={
            "model_size": model_size,
            "num_envs": env.num_envs,
            "num_steps_per_env": num_steps_per_env,
            "precision": self.alg.precision,
            "fp32_residual_fallback": bool(fp32_residual_fallback),
            "mega_step_graph": self.step_opt_report.get("mega_step_graph", False),
            **arch,
          },
        )
      except Exception as e:
        print(
          f"[WARN] wandb init failed ({e}); falling back to TensorBoard only.",
          flush=True,
        )

    self.writer: Any = None
    self._wandb_async_handled = False
    if self.is_main_rank:
      if self.wandb_run is not None and enable_cpu_optimizations:
        raw_writer: SummaryWriter = WandbSummaryWriter(log_dir=str(self.log_dir))
        self.writer = BatchedAsyncLogWriter(raw_writer, worker_cpu_ids=io_cpus)
        self._wandb_async_handled = True
      else:
        raw_writer = SummaryWriter(log_dir=str(self.log_dir))
        self.writer = (
          BatchedAsyncLogWriter(raw_writer, worker_cpu_ids=io_cpus)
          if enable_cpu_optimizations
          else raw_writer
        )

  def _build_ckpt_dict(self) -> dict[str, Any]:
    actor_opt_sd, critic_opt_sd = self.alg.export_optimizer_state_dicts()
    ckpt: dict[str, Any] = {
      "iter": self.current_iter,
      "model_state_dict": _strip_orig_mod_keys(self.policy.state_dict()),
      "actor_optimizer": actor_opt_sd,
      "critic_optimizer": critic_opt_sd,
      "actor_lr": self.alg.actor_lr,
      "critic_lr": self.alg.critic_lr,
      "precision": self.alg.precision,
    }
    a_sc, c_sc = self.alg.export_scaler_state_dicts()
    if a_sc is not None:
      ckpt["actor_scaler"] = a_sc
    if c_sc is not None:
      ckpt["critic_scaler"] = c_sc
    return ckpt

  def save(self, path: Path, *, blocking: bool = False) -> None:
    if not self.is_main_rank:
      return
    ckpt = self._build_ckpt_dict()
    if self._async_ckpt is not None and not blocking:
      self._async_ckpt.submit_save(ckpt, path)
    else:
      torch.save(ckpt, path)

  def load(self, path: Path) -> None:
    ckpt = torch.load(path, map_location=self.device, weights_only=False)
    adapted = _adapt_state_dict_for_module(self.policy, ckpt["model_state_dict"])
    self.policy.load_state_dict(adapted, strict=True)
    self.alg.load_optimizer_state_dicts(
      ckpt["actor_optimizer"],
      ckpt["critic_optimizer"],
      actor_lr=ckpt.get("actor_lr"),
      critic_lr=ckpt.get("critic_lr"),
    )
    self.alg.load_scaler_state_dicts(
      ckpt.get("actor_scaler"),
      ckpt.get("critic_scaler"),
    )
    self.current_iter = int(ckpt.get("iter", 0))

  def close(self) -> None:
    try:
      cmd: BfmMotionCommand = self.env.command_manager.get_term("motion")  # type: ignore[assignment]
      if getattr(cmd, "_train_gpu_cache", None) is not None:
        cmd._train_gpu_cache.wait_prefetch()  # type: ignore[union-attr]
    except Exception:
      pass
    if self._async_ckpt is not None:
      try:
        self._async_ckpt.flush()
        self._async_ckpt.close()
      finally:
        self._async_ckpt = None
    if self.writer is not None:
      if hasattr(self.writer, "flush"):
        self.writer.flush()
      if hasattr(self.writer, "close"):
        self.writer.close()

  @torch.no_grad()
  def evaluate_modes(self, max_steps: int = 150) -> dict[str, float]:
    """Held-out evaluation across WholeBody-14 and Pelvis-1 control modes."""
    cmd: BfmMotionCommand = self.env.command_manager.get_term("motion")  # type: ignore[assignment]
    results: dict[str, float] = {}
    self.policy.eval()
    try:
      for mode_name in ("WholeBody-14", "Pelvis-1"):
        if mode_name not in cmd.mode_names:
          continue
        mode_idx = cmd.mode_names.index(mode_name)
        cmd.set_eval_mode(True, use_test_set=True, fixed_mode_index=mode_idx)
        obs_raw, _ = self.env.reset()
        obs = _as_tensor_obs(obs_raw)
        mega_graph = getattr(self.env, "_mega_step_graph", None)
        if mega_graph is not None:
          mega_graph.begin_iteration(max_steps)
        err_g_acc = torch.zeros((), device=self.device, dtype=torch.float64)
        err_rel_acc = torch.zeros((), device=self.device, dtype=torch.float64)
        for _ in range(max_steps):
          actions = self.alg.act_inference(obs)
          obs_raw, _, _, _, _ = self.env.step(actions)
          obs = _as_tensor_obs(obs_raw)
          err_g_acc += torch.nanmean(cmd.metrics["error_body_pos_g"]).to(torch.float64)
          err_rel_acc += torch.nanmean(cmd.metrics["error_body_pos_relative"]).to(
            torch.float64
          )
        mean_g, mean_rel = (
          torch.stack([err_g_acc, err_rel_acc]) / float(max_steps)
        ).tolist()
        results[f"eval/{mode_name}_error_body_pos_g"] = mean_g
        results[f"eval/{mode_name}_error_body_pos_rel"] = mean_rel
    finally:
      cmd.set_eval_mode(False, use_test_set=False, fixed_mode_index=None)
      obs_raw, _ = self.env.reset()
      self._obs = _as_tensor_obs(obs_raw)
      self.policy.train()
    return results

  def learn(self, num_iterations: int | None = None) -> dict[str, float]:
    total_iters = num_iterations if num_iterations is not None else self.max_iterations
    cmd: BfmMotionCommand = self.env.command_manager.get_term("motion")  # type: ignore[assignment]
    last_stats: dict[str, float] = {}
    start_iter = self.current_iter

    try:
      for it in range(start_iter, start_iter + total_iters):
        self.current_iter = it + 1
        t0 = time.perf_counter()
        ep_rew_acc = torch.zeros((), device=self.device, dtype=torch.float64)
        mega_graph = getattr(self.env, "_mega_step_graph", None)
        if mega_graph is not None:
          mega_graph.begin_iteration(self.num_steps_per_env)

        with torch.no_grad():
          for _ in range(self.num_steps_per_env):
            actions, values, logp, mu, sigma = self.alg.act(self._obs)
            # Stage pre-step obs BEFORE env.step() so EnvFullStepGraph in-place mutations never clobber obs!
            self.alg.storage.stage_obs(self._obs)  # type: ignore[union-attr]
            next_obs_raw, rewards, terminated, truncated, _ = self.env.step(actions)
            next_obs = _as_tensor_obs(next_obs_raw)
            dones = (terminated | truncated).to(torch.uint8)
            # Use torch.where so a non-finite value on a non-truncated step cannot produce NaN*0.0=NaN.
            bootstrapped_rew = torch.where(
              truncated.bool(),
              rewards + self.alg.cfg.gamma * values.squeeze(-1),
              rewards,
            )
            self.alg.storage.commit_transition(  # type: ignore[union-attr]
              actions, bootstrapped_rew, dones, values, logp, mu, sigma
            )
            self._obs = next_obs
            ep_rew_acc += rewards.mean().to(torch.float64)

          last_values = self.alg.evaluate(self._obs)
          self.alg.storage.compute_returns(  # type: ignore[union-attr]
            last_values, self.alg.cfg.gamma, self.alg.cfg.lam
          )

        # Single coalesced D2H sync for rollout stats (incl. non-finite rollout value count).
        nf_rollout_vals = (
          (~torch.isfinite(self.alg.storage.values)).sum().to(torch.float64)  # type: ignore[union-attr]
        )
        roll_vec = torch.stack(
          [
            ep_rew_acc / self.num_steps_per_env,
            torch.nanmean(cmd.metrics["error_body_pos_g"]).to(torch.float64),
            torch.nanmean(cmd.metrics["error_anchor_pos"]).to(torch.float64),
            nf_rollout_vals,
          ]
        ).tolist()

        t_col = time.perf_counter() - t0
        t1 = time.perf_counter()
        # L1: Overlap background PCIe shard rotation behind PPO update!
        cmd.maybe_prefetch_gpu_cache()
        stats = self.alg.update()
        cmd.maybe_swap_gpu_cache()
        t_upd = time.perf_counter() - t1

        if (it + 1) % 10 == 0:
          cmd.update_adaptive_sampling()

        fps = (self.env.num_envs * self.num_steps_per_env * self.world_size) / max(
          t_col + t_upd, 1e-6
        )
        stats["train/mean_step_reward"] = roll_vec[0]
        stats["train/error_body_pos_g"] = roll_vec[1]
        stats["train/error_anchor_pos"] = roll_vec[2]
        stats["rollout/nonfinite_values"] = roll_vec[3]
        stats["perf/fps"] = fps
        stats["perf/collect_s"] = t_col
        stats["perf/update_s"] = t_upd

        if self.eval_interval > 0 and (it + 1) % self.eval_interval == 0:
          stats.update(self.evaluate_modes(max_steps=150))

        if self.writer is not None:
          if hasattr(self.writer, "step_batch"):
            # Bug 2 fix: BatchedAsyncLogWriter.step_batch() takes 0 positional args!
            with self.writer.step_batch():
              for k, v in stats.items():
                self.writer.add_scalar(k, v, it + 1)
          else:
            for k, v in stats.items():
              self.writer.add_scalar(k, v, it + 1)

        if self.wandb_run is not None and not self._wandb_async_handled:
          self.wandb_run.log(stats, step=it + 1)

        if self.is_main_rank and ((it + 1) % 10 == 0 or it == start_iter):
          nf_a = int(stats["train/nonfinite_actor_steps"])
          nf_c = int(stats["train/nonfinite_critic_steps"])
          nf_v = int(stats["rollout/nonfinite_values"])
          nf_str = f" | nf=a{nf_a}/c{nf_c}/v{nf_v}" if (nf_a or nf_c or nf_v) else ""
          print(
            f"[iter {it + 1:05d}] FPS={fps:9.0f} (col={t_col:.2f}s upd={t_upd:.2f}s) | "
            f"rew={stats['train/mean_step_reward']:.3f} | err_g={stats['train/error_body_pos_g']:.3f}m | "
            f"v_loss={stats['loss/value']:.4f} | kl={stats['train/kl']:.4f} | alr={stats['train/actor_lr']:.2e} | clr={stats['train/critic_lr']:.2e}{nf_str}",
            flush=True,
          )

        if self.save_interval > 0 and (it + 1) % self.save_interval == 0:
          self.save(self.log_dir / f"model_{it + 1}.pt")
        last_stats = stats

      self.save(self.log_dir / f"model_{self.current_iter}.pt", blocking=True)
    finally:
      self.close()
    return last_stats
