"""ActorCriticHumanoidTransformer ported 1:1 from ScaleBFM (FP32-safe Normal, zero-cat split emb)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from .humanoid_transformer import HumanoidTransformer, TaskEmbedder


class ActorCriticHumanoidTransformer(nn.Module):
  is_recurrent = False

  def __init__(
    self,
    obs_example: dict[str, torch.Tensor],
    num_actions: int,
    *,
    embedding_dim: int = 256,
    num_heads: int = 4,
    ff_dim: int = 256,
    num_layers: int = 4,
    critic_embedding_dim: int | None = None,
    critic_num_heads: int | None = None,
    critic_ff_dim: int | None = None,
    critic_num_layers: int | None = None,
    use_transformer_critic: bool = True,
    task_embedder_hidden_dims: list[int] | tuple[int, ...] = (),
    reduced_task_dim: int | None = None,
    init_noise_std: float = 0.8,
    noise_std_type: str = "scalar",
    state_dependent_std: bool = False,
    std_clamp_range: tuple[float, float] = (0.001, 1.0),
    use_fused_add_rmsnorm: bool = True,
    fp32_residual_fallback: bool = False,
  ):
    super().__init__()
    num_actor_prop_obs = obs_example["policy"].shape[-1]
    num_actor_task_obs = obs_example["policy_task"].shape[-1]
    num_critic_prop_obs = obs_example["critic"].shape[-1]
    num_critic_task_obs = obs_example["critic_task"].shape[-1]

    self.has_mode = "mode" in obs_example
    if self.has_mode:
      assert "mode_mapping" in obs_example
      assert obs_example["mode_mapping"].shape[-1] == num_actor_task_obs
      num_actor_task_obs += obs_example["mode"].shape[-1]

    self.state_dependent_std = state_dependent_std
    self.std_clamp_range = std_clamp_range
    self.noise_std_type = noise_std_type
    self.use_transformer_critic = use_transformer_critic
    self.fp32_residual_fallback = bool(fp32_residual_fallback)

    self.actor = HumanoidTransformer(
      prop_obs_dim=num_actor_prop_obs,
      action_dim=num_actions,
      output_dim=2 * num_actions if state_dependent_std else num_actions,
      embed_dim=embedding_dim,
      num_heads=num_heads,
      ff_dim=ff_dim,
      num_layers=num_layers,
      use_fused_add_rmsnorm=use_fused_add_rmsnorm,
      fp32_residual_fallback=fp32_residual_fallback,
    )
    self.actor_task_embedder = TaskEmbedder(
      task_obs_dim=num_actor_task_obs,
      embedding_dim=embedding_dim,
      reduced_task_dim=reduced_task_dim,
      hidden_dims=list(task_embedder_hidden_dims),
    )

    c_dim = embedding_dim if critic_embedding_dim is None else critic_embedding_dim
    c_heads = num_heads if critic_num_heads is None else critic_num_heads
    c_ff = ff_dim if critic_ff_dim is None else critic_ff_dim
    c_layers = num_layers if critic_num_layers is None else critic_num_layers
    self.critic = HumanoidTransformer(
      prop_obs_dim=num_critic_prop_obs,
      action_dim=num_actions,
      output_dim=1,
      embed_dim=c_dim,
      num_heads=c_heads,
      ff_dim=c_ff,
      num_layers=c_layers,
      use_fused_add_rmsnorm=use_fused_add_rmsnorm,
      fp32_residual_fallback=fp32_residual_fallback,
    )
    self.critic_task_embedder = TaskEmbedder(
      task_obs_dim=num_critic_task_obs,
      embedding_dim=c_dim,
      reduced_task_dim=None,
      hidden_dims=list(task_embedder_hidden_dims),
    )

    self.actor.init_weights()
    self.actor_task_embedder.init_weights()
    self.critic.init_weights()
    self.critic_task_embedder.init_weights()

    if not state_dependent_std:
      if noise_std_type == "scalar":
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
      elif noise_std_type == "log":
        self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
      else:
        raise ValueError(f"Unknown noise_std_type: {noise_std_type}")

    self.distribution: Normal | None = None
    Normal.set_default_validate_args(False)

  def _extract_actor_obs_split(
    self, obs: dict[str, torch.Tensor]
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Extract (prop, masked_task, action, mode_or_none) without allocating a 267-dim cat buffer."""
    prop_obs = obs["policy"]
    if prop_obs.dim() == 2:
      prop_obs = prop_obs.unsqueeze(-2)
    task_obs = obs["policy_task"]
    if task_obs.dim() == 2:
      task_obs = task_obs.unsqueeze(-2)
    action_obs = obs["action"]
    if action_obs.dim() == 2:
      action_obs = action_obs.unsqueeze(-2)

    if self.has_mode:
      mode_obs = obs["mode"]
      if "mode_mapping" in obs:
        mode_mapping = obs["mode_mapping"]
        if mode_mapping.dim() == 2:
          mode_mapping = mode_mapping.unsqueeze(-2)
        # Non-inplace multiplication so stored observations are never mutated.
        task_obs = task_obs * mode_mapping
      return prop_obs, task_obs, action_obs, mode_obs

    return prop_obs, task_obs, action_obs, None

  def get_actor_obs(
    self, obs: dict[str, torch.Tensor], inference: bool = False
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del inference
    prop_obs, task_obs, action_obs, mode_obs = self._extract_actor_obs_split(obs)
    if mode_obs is not None:
      if mode_obs.dim() == 2:
        mode_obs = mode_obs.unsqueeze(-2).expand(-1, task_obs.shape[-2], -1)
      task_obs = torch.cat([task_obs, mode_obs.to(dtype=task_obs.dtype)], dim=-1)
    return prop_obs, task_obs, action_obs

  def get_critic_obs(
    self, obs: dict[str, torch.Tensor]
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prop_obs = obs["critic"]
    if prop_obs.dim() == 2:
      prop_obs = prop_obs.unsqueeze(-2)
    task_obs = obs["critic_task"]
    if task_obs.dim() == 2:
      task_obs = task_obs.unsqueeze(-2)
    action_obs = obs["action"]
    if action_obs.dim() == 2:
      action_obs = action_obs.unsqueeze(-2)
    return prop_obs, task_obs, action_obs

  def compute_action_dist_params(
    self, obs: dict[str, torch.Tensor]
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute FP32 Gaussian (mean, std) using zero-cat split task embedder (A3c/A3d)."""
    p, t, a, m = self._extract_actor_obs_split(obs)
    task_tokens = (
      self.actor_task_embedder(t, m) if m is not None else self.actor_task_embedder(t)
    )
    if self.state_dependent_std:
      raw_mean, raw_std = torch.chunk(self.actor(p, a, task_tokens), 2, dim=-1)
      mean = raw_mean.float()
      raw_std_f = raw_std.float()
      std = raw_std_f if self.noise_std_type == "scalar" else torch.exp(raw_std_f)
      std = torch.clamp(std, min=self.std_clamp_range[0], max=self.std_clamp_range[1])
    else:
      mean = self.actor(p, a, task_tokens).float()
      base = (
        self.std.float()
        if self.noise_std_type == "scalar"
        else torch.exp(self.log_std.float())
      )
      std = torch.clamp(
        base, min=self.std_clamp_range[0], max=self.std_clamp_range[1]
      ).expand_as(mean)
    return mean, std

  def _update_distribution(
    self,
    prop_obs: torch.Tensor,
    task_obs: torch.Tensor,
    action_obs: torch.Tensor,
    mode_obs: torch.Tensor | None = None,
  ) -> None:
    task_tokens = (
      self.actor_task_embedder(task_obs, mode_obs)
      if mode_obs is not None
      else self.actor_task_embedder(task_obs)
    )
    if self.state_dependent_std:
      raw_mean, raw_std = torch.chunk(
        self.actor(prop_obs, action_obs, task_tokens), 2, dim=-1
      )
      # Bug 6 fix: always compute Normal/log_prob/entropy in FP32 even under FP16/BF16 autocast!
      mean = raw_mean.float()
      raw_std_f = raw_std.float()
      std = raw_std_f if self.noise_std_type == "scalar" else torch.exp(raw_std_f)
      std = torch.clamp(std, min=self.std_clamp_range[0], max=self.std_clamp_range[1])
    else:
      mean = self.actor(prop_obs, action_obs, task_tokens).float()
      base = (
        self.std.float()
        if self.noise_std_type == "scalar"
        else torch.exp(self.log_std.float())
      )
      std = torch.clamp(
        base, min=self.std_clamp_range[0], max=self.std_clamp_range[1]
      ).expand_as(mean)
    self.distribution = Normal(mean, std)

  def update_distribution(self, obs: dict[str, torch.Tensor]) -> None:
    p, t, a, m = self._extract_actor_obs_split(obs)
    self._update_distribution(p, t, a, m)

  def act(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
    p, t, a, m = self._extract_actor_obs_split(obs)
    self._update_distribution(p, t, a, m)
    assert self.distribution is not None
    return self.distribution.sample()

  def act_inference(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
    p, t, a, m = self._extract_actor_obs_split(obs)
    task_tokens = (
      self.actor_task_embedder(t, m) if m is not None else self.actor_task_embedder(t)
    )
    out = self.actor(p, a, task_tokens).float()
    return torch.chunk(out, 2, dim=-1)[0] if self.state_dependent_std else out

  def evaluate(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
    p, t, a = self.get_critic_obs(obs)
    task_tokens = self.critic_task_embedder(t)
    return self.critic(p, a, task_tokens)

  @property
  def action_mean(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.mean

  @property
  def action_std(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.stddev

  @property
  def entropy(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.entropy().sum(dim=-1)

  def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.log_prob(actions.float()).sum(dim=-1)

  @property
  def actor_parameters(self) -> list[nn.Parameter]:
    params = list(self.actor.parameters()) + list(self.actor_task_embedder.parameters())
    if not self.state_dependent_std:
      params.append(self.std if self.noise_std_type == "scalar" else self.log_std)
    return params

  @property
  def critic_parameters(self) -> list[nn.Parameter]:
    return list(self.critic.parameters()) + list(self.critic_task_embedder.parameters())
